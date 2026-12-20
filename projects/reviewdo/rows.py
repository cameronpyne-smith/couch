import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from projects.reviewdo import chains

RUNS = Path.home() / "training-runs" / "reviewdo-chains"
UNITS = RUNS / "units-all"
COMMITS = RUNS / "old-commits-3.json"
OUT = Path.home() / "training-data" / "code" / "reviewdo-chain-rows"
SOURCE = chains.REVIEWDO / "internal" / "review" / "units.go"
MODEL = "Qwen/Qwen3.8-27B"
WHOLE = ("chain", "residual")
SEVERITY = "major"
TITLE = 80
PER_FINDING = 2
FIT = 7200
BUCKET = 4000
NUMBERED = re.compile(r"^ *(\d+) (.) (.*)$")


def constant(source, name):
    return re.search(rf"const {name} = `(.*?)`", source, re.S).group(1)


def system_text(source):
    return constant(source, "ChainNote") + constant(source, "UnitPrompt")


def quote(text, path, line):
    inside = False
    for row in text.splitlines():
        if row.startswith("#"):
            inside = row.startswith("### ") and f"{path} lines " in row
            continue
        match = NUMBERED.match(row) if inside else None
        if match and int(match.group(1)) == line and match.group(2) != "-":
            return match.group(3).strip()
    return None


def title(body):
    first = re.split(r"(?<=[.!?])\s|\n", body.strip(), maxsplit=1)[0].strip()
    return first if len(first) <= TITLE else first[: TITLE - 1].rstrip() + "…"


def finding(judgement, text):
    if judgement["line"] is None or not judgement["text"].strip():
        return None
    quoted = quote(text, judgement["path"], judgement["line"])
    if not quoted:
        return None
    body = judgement["text"].strip()
    return {"path": judgement["path"], "line": judgement["line"], "quote": quoted, "title": title(body), "severity": SEVERITY, "body": body}


def pick(units, indices, limit=PER_FINDING):
    whole = [i for i in indices if units[i]["kind"] in WHOLE]
    order = sorted(whole, key=lambda i: (units[i]["kind"] != "chain", units[i].get("role") != "entry", units[i]["bytes"], i))
    return order[:limit]


def answer(findings):
    seen, kept = set(), []
    for item in sorted(findings, key=lambda f: (f["path"], f["line"], f["body"])):
        key = (item["path"], item["line"], item["body"])
        if key not in seen:
            seen.add(key)
            kept.append(item)
    return json.dumps({"contracts": [], "findings": kept}, ensure_ascii=False)


def row(system, unit, findings, **meta):
    return {"system": system, "prompt": "\n" + unit["text"], "answer": answer(findings), "label": "bug" if findings else "clean", "kind": unit["kind"], "bytes": unit["bytes"], **meta}


def unit_file(repo, number, commit):
    return UNITS / f"{repo.split('/')[-1]}-{number}-{commit[:10]}.jsonl"


def load_units(repo, number, commit):
    path = unit_file(repo, number, commit) if commit else None
    if path is None or not path.exists():
        return None
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def commit_rows(system, units, judgements, meta, tally):
    valid, chosen, marks = {}, set(), {}
    for judgement in judgements:
        changed, _ = chains.holders(units, judgement)
        for index in changed:
            marks.setdefault(index, set()).add(judgement["label"])
        if judgement["label"] != "valid" or not changed:
            continue
        made = {index: finding(judgement, units[index]["text"]) for index in changed if units[index]["kind"] in WHOLE}
        usable = [index for index, item in made.items() if item]
        tally["valid finding, usable" if usable else "valid finding, no line or quote or whole unit"] += 1
        chosen.update(pick(units, usable))
        for index in usable:
            valid.setdefault(index, []).append(made[index])
    bugs, clean, spare = [], [], []
    for index, unit in enumerate(units):
        if unit["kind"] not in WHOLE:
            continue
        labels = marks.get(index, set())
        here = {**meta, "index": index}
        if index in chosen:
            bugs.append(row(system, unit, valid[index], **here))
        elif "valid" in labels:
            continue
        elif "clean" in labels:
            clean.append(row(system, unit, [], clean="reader", **here))
        elif "invalid" in labels:
            clean.append(row(system, unit, [], clean="invalid only", **here))
        else:
            spare.append(row(system, unit, [], clean="unlabelled", **here))
    return bugs, clean, spare


def matched(bugs, clean, spare, seed):
    rng = random.Random(seed)
    pools = {}
    for item in spare:
        pools.setdefault(item["bytes"] // BUCKET, []).append(item)
    for pool in pools.values():
        rng.shuffle(pool)
    wanted = Counter(item["bytes"] // BUCKET for item in bugs)
    wanted.subtract(Counter(item["bytes"] // BUCKET for item in clean))
    drawn = []
    for bucket, count in sorted(wanted.items()):
        drawn += pools.get(bucket, [])[: max(count, 0)]
    return drawn


def count_tokens(rows):
    from transformers import AutoTokenizer

    from finetune import sft

    tokeniser = AutoTokenizer.from_pretrained(MODEL)
    for item in rows:
        item["tokens"] = len(sft.encode(item, tokeniser)[0])


def write(path, rows):
    path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows))


def build(seed, val_rows):
    system = system_text(SOURCE.read_text())
    held = {(c["repo"], c["n"]) for c in json.loads(COMMITS.read_text()) if c["held"]}
    tally = Counter()
    sides = {False: ([], [], []), True: ([], [], [])}
    for pr, made in chains.labelled():
        by_commit = {}
        for judgement in made:
            by_commit.setdefault(judgement["commit"], []).append(judgement)
        for commit, judgements in by_commit.items():
            units = load_units(pr["repo"], pr["number"], commit)
            if units is None:
                continue
            meta = {"repo": pr["repo"], "number": pr["number"], "commit": commit}
            side = sides[(pr["repo"].split("/")[-1], pr["number"]) in held]
            for kept, new in zip(side, commit_rows(system, units, judgements, meta, tally)):
                kept.extend(new)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (bugs, clean, spare) in (("train", sides[False]), ("val", sides[True])):
        rows = bugs + clean + matched(bugs, clean, spare, seed)
        count_tokens(rows)
        fits = [item for item in rows if item["tokens"] <= FIT]
        write(OUT / f"{name}-all.jsonl", rows)
        if name == "val":
            random.Random(seed).shuffle(fits)
            fits = fits[:val_rows]
        write(OUT / f"{name}.jsonl", fits)
        for label, group in (("all", rows), ("fits", fits)):
            print(name, label, len(group), sorted(Counter((item["label"], item.get("clean", "")) for item in group).items()))
    print(sorted(tally.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-rows", type=int, default=200)
    args = parser.parse_args()
    build(args.seed, args.val_rows)
