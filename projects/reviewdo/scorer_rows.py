import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from projects.pr_reviews.dataset import SYSTEM, write_jsonl
from projects.pr_reviews.packets import REVIEW
from projects.pr_reviews.verdicts import load_verdicts, manifest

OUTPUT = Path.home() / "training-data" / "code" / "reviewdo-scorer"
BENCH = Path.home() / "code" / "reviewdo" / "bench"
BENCH_SETS = ("smoke.json", "cs-ts.json")
MODEL_LABELS = {"real": "valid", "not_bug": "invalid"}
REVIEWER_LABELS = {"contained": "valid", "invalid": "invalid"}
HELD_OUT_SHARE = 0.25
PROMPT_START = "## Prompt the models saw\n"
GOLD_START = "\n## Gold answer"
VERDICT_LINE = re.compile(r"^Verdict:.*$\n?", re.MULTILINE)


def section(packet, heading):
    start = packet.find(heading)
    if start < 0:
        return None
    body = packet.index("\n", start) + 1
    end = packet.find("\n## ", body)
    return packet[body : len(packet) if end < 0 else end].strip()


def prompt_of(packet):
    start = packet.index(PROMPT_START) + len(PROMPT_START)
    return packet[start : packet.index(GOLD_START, start)].strip()


def finding_of(packet, subject):
    heading = "## Gold answer" if subject == "label" else f"## Finding by {subject} "
    text = section(packet, heading)
    return None if text is None else VERDICT_LINE.sub("", text).strip()


def latest(verdicts):
    kept = {}
    for row in verdicts:
        kept[(row["set"], row["split"], int(row["index"]), row["subject"])] = row
    return kept


def label_of(subject, verdict):
    return (REVIEWER_LABELS if subject == "label" else MODEL_LABELS).get(verdict)


def build(verdicts, review=REVIEW):
    rows, manifests = [], {}
    for (set_name, split, index, subject), verdict in sorted(latest(verdicts).items()):
        answer = label_of(subject, verdict["verdict"])
        packet_path = review / set_name / split / f"{index:04d}.md"
        if answer is None or not packet_path.exists():
            continue
        packet = packet_path.read_text()
        finding = finding_of(packet, subject)
        if not finding:
            continue
        if (set_name, split) not in manifests:
            manifests[(set_name, split)] = manifest({"set": set_name, "split": split})
        entry = manifests[(set_name, split)][index]
        rows.append({
            "system": SYSTEM,
            "prompt": f"{prompt_of(packet)}\n\nFinding:\n{finding}",
            "answer": answer,
            "source": "reviewer" if subject == "label" else "model",
            "subject": subject,
            "repo": entry["repo"],
            "number": entry["number"],
            "path": entry.get("path"),
            "set": set_name,
            "split": split,
            "index": index,
        })
    return rows


def bench_prs(bench=BENCH):
    return {(item["repo"], str(item["number"])) for name in BENCH_SETS for item in json.loads((bench / name).read_text())}


def held_out_repos(rows, share=HELD_OUT_SHARE):
    counts = Counter(row["repo"] for row in rows if row["source"] == "model")
    order = sorted(counts, key=lambda repo: hashlib.sha256(repo.encode()).hexdigest())
    chosen, total = set(), 0
    for repo in order:
        if total >= share * sum(counts.values()):
            break
        chosen.add(repo)
        total += counts[repo]
    return chosen


def split_rows(rows, bench, held_out):
    train, test = [], []
    for row in rows:
        apart = (row["repo"], str(row["number"])) in bench or row["repo"] in held_out
        if not apart:
            train.append(row)
        elif row["source"] == "model":
            test.append(row)
    return train, test


def unique(rows):
    seen = {}
    for row in rows:
        seen.setdefault((row["prompt"], row["answer"]), row)
    return list(seen.values())


if __name__ == "__main__":
    rows = unique(build(load_verdicts()))
    train, test = split_rows(rows, bench_prs(), held_out_repos(rows))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_jsonl(OUTPUT / "train.jsonl", train)
    write_jsonl(OUTPUT / "val.jsonl", test)
    for name, part in (("train", train), ("val", test)):
        print(name, len(part), dict(Counter((row["source"], row["answer"]) for row in part)), "repositories", len({row["repo"] for row in part}))
