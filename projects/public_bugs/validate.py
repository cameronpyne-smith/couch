import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from projects.pr_reviews.dataset import write_jsonl
from projects.public_bugs.dataset import clone_of, load
from projects.public_bugs.recall import TOP, Judge, answers, cache_path, candidate, mark, same_rows, whole_match

BRIEFS = Path(__file__).parent / "briefs"
SHOWN = ("valid", "invalid", "depends")
REPOSITORY = ("fixed-later", "real", "not-real", "unclear")
KEY = ("repo", "commit", "path", "line")


def finding_id(example, text):
    return hashlib.sha256(json.dumps([*(str(example[key]) for key in KEY), candidate(text)]).encode()).hexdigest()[:12]


def unmatched(rows, split, judge, top=TOP):
    found = {}
    for row, example, marks in zip(rows, split, mark(rows, split, judge, top)):
        for answer, broken, hit in zip(answers(row)[:top], marks["breaks"], marks["hits"]):
            if broken and not hit:
                entry = {key: example[key] for key in KEY} | {"text": answer["text"].strip()}
                found.setdefault(finding_id(example, answer["text"]), entry)
    return found


def packets(findings, examples, header):
    groups = {}
    for identity, finding in findings.items():
        groups.setdefault(tuple(str(finding[key]) for key in KEY), []).append((identity, finding["text"]))
    texts = []
    for key, items in sorted(groups.items()):
        example = examples[key]
        head = "".join(f"{name}: {value}\n" for name, value in (("repo", example["repo"]), ("clone", clone_of(example["repo"])), ("commit", example["commit"]), ("path", example["path"]), ("line", example["line"]))) + "\n" if header else ""
        texts.append(head + "# Code shown to the reviewer\n\n" + example["prompt"] + "\n\n" + "".join(f"# Finding {identity}\n\n{text}\n\n" for identity, text in items))
    return texts


def write_packets(out, texts, brief, scratch):
    out.mkdir(parents=True, exist_ok=True)
    for number, text in enumerate(texts, 1):
        (out / f"{number:03d}.md").write_text(text)
    (out / "BRIEF.md").write_text((BRIEFS / brief).read_text().replace("{folder}", str(out)).replace("{scratch}", str(scratch)))
    print(f"{len(texts)} files, {sum(len(text) for text in texts):,} characters, brief {out / 'BRIEF.md'}")


def by_key(split):
    return {tuple(str(example[key]) for key in KEY): example for example in split}


def read_ledger(path):
    return {entry["id"]: entry for entry in load(path)} if path.exists() else {}


def write_ledger(path, ledger):
    write_jsonl(path, list(ledger.values()))


def run_shown(args):
    split = load(args.split)
    ledger = read_ledger(args.ledger)
    new = {}
    for named in args.answers:
        path = Path(named.split("=", 1)[1])
        rows = load(path)
        assert same_rows(rows, split), f"{path} is not on {args.split}"
        judge = Judge(cache_path(path, True), whole_match)
        found = unmatched(rows, split, judge)
        assert judge.calls == 0, f"{path} has unjudged answers; run recall table first"
        new.update({identity: finding for identity, finding in found.items() if identity not in ledger})
    for identity, finding in new.items():
        ledger[identity] = {"id": identity, **finding, "shown": None, "repository": None, "fix_commit": "", "claim": "", "evidence": ""}
    write_ledger(args.ledger, ledger)
    waiting = {identity: entry for identity, entry in ledger.items() if entry["shown"] is None}
    print(f"{len(new)} new findings, {len(waiting)} waiting for the shown-code read")
    write_packets(args.out, packets(waiting, by_key(split), header=False), "shown-code.txt", args.scratch)


def run_repository(args):
    ledger = read_ledger(args.ledger)
    waiting = {identity: entry for identity, entry in ledger.items() if entry["shown"] in ("valid", "depends") and entry["repository"] is None}
    print(f"{len(waiting)} findings waiting for the repository read")
    write_packets(args.out, packets(waiting, by_key(load(args.split)), header=True), "repository.txt", args.scratch)


def resolve(repo, commit):
    found = re.search(r"\b[0-9a-f]{7,40}\b", commit or "")
    if not found:
        return ""
    return subprocess.run(["git", "-C", str(clone_of(repo)), "rev-parse", "--verify", "-q", found.group(0) + "^{commit}"], capture_output=True, text=True).stdout.strip()


def merge(ledger, labels, resolve=resolve):
    for label in labels:
        entry = ledger[label["id"]]
        if label["label"] in SHOWN:
            entry["shown"] = label["label"]
            entry["claim"] = entry["claim"] or label.get("claim", "")
        else:
            assert label["label"] in REPOSITORY, label
            entry["repository"] = label["label"]
            entry["claim"] = label.get("claim") or entry["claim"]
            entry["evidence"] = label.get("evidence", "")
            entry["fix_commit"] = resolve(entry["repo"], label.get("commit") or label.get("evidence")) if label["label"] == "fixed-later" else ""
    return ledger


def run_merge(args):
    ledger = merge(read_ledger(args.ledger), [label for path in args.labels for label in load(path)])
    write_ledger(args.ledger, ledger)
    print("shown", dict(Counter(str(entry["shown"]) for entry in ledger.values())), "repository", dict(Counter(str(entry["repository"]) for entry in ledger.values())))


def new_confirmed(ledger, split, confirmed, today):
    examples = by_key(split)
    seen = {(*(str(entry[key]) for key in KEY), entry["fix_commit"]) for entry in confirmed}
    added = {}
    for identity, entry in ledger.items():
        key = tuple(str(entry[k]) for k in KEY)
        example = examples[key]
        if entry["repository"] == "fixed-later" and entry["fix_commit"] and entry["fix_commit"] != example.get("fix_commit"):
            status, fix = "fixed", entry["fix_commit"]
        elif entry["repository"] == "real":
            status, fix = "unfixed", ""
        else:
            continue
        if (*key, fix) in seen:
            continue
        added.setdefault((*key, fix), {**{k: example[k] for k in KEY}, "status": status, "fix_commit": fix, "claim": entry["claim"], "found": today, "findings": []})["findings"].append(identity)
    return list(added.values())


def run_confirm(args):
    confirmed = load(args.confirmed) if args.confirmed.exists() else []
    added = new_confirmed(read_ledger(args.ledger), load(args.split), confirmed, args.date)
    write_jsonl(args.confirmed, confirmed + added)
    print(f"{len(added)} new entries", dict(Counter(entry["status"] for entry in added)), f"; now run dataset apply-confirmed --split {args.split} --confirmed {args.confirmed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    shown = commands.add_parser("shown", help="add a run's unmatched findings to the ledger and write files for the shown-code read")
    shown.add_argument("answers", nargs="+", help="NAME=PATH of an answers file already scored by recall table --whole-reference")
    repository = commands.add_parser("repository", help="write files for the repository read of findings the shown code did not refute")
    for command in (shown, repository):
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--scratch", type=Path, required=True, help="where readers keep helper scripts")
    merged = commands.add_parser("merge", help="record reader labels in the ledger")
    merged.add_argument("labels", type=Path, nargs="+")
    confirm = commands.add_parser("confirm", help="append newly confirmed bugs to the confirmed file")
    confirm.add_argument("--confirmed", type=Path, required=True)
    confirm.add_argument("--date", required=True)
    for command in (shown, repository, merged, confirm):
        command.add_argument("--ledger", type=Path, required=True, help="every finding read so far, one per line")
    for command in (shown, repository, confirm):
        command.add_argument("--split", type=Path, required=True)
    args = parser.parse_args()
    {"shown": run_shown, "repository": run_repository, "merge": run_merge, "confirm": run_confirm}[args.command](args)
