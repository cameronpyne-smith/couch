import argparse
import json
import re
import subprocess
from collections import Counter
from functools import lru_cache

from projects.pr_reviews.dataset import GOLDEN
from projects.pr_reviews.packets import REVIEW, clone_for
from projects.pr_reviews.verdicts import load_verdicts

BASE = "Qwen/Qwen3.8-27B"
MODEL_VERDICTS = {"real": "valid", "not_bug": "invalid"}
LABEL_VERDICTS = {"contained": ("valid", True), "needs_context": ("valid", False), "invalid": ("invalid", None)}
NUMBERED = re.compile(r"^\s*(\d+)   ")


def section(text, heading):
    start = text.find(heading)
    if start < 0:
        return None
    start = text.index("\n", start) + 1
    end = text.find("\n## ", start)
    return text[start : len(text) if end < 0 else end].strip()


def shown_lines(packet):
    prompt = section(packet, "## Prompt the models saw") or ""
    fenced = prompt.split("````")[1] if "````" in prompt else prompt
    shown = fenced.split("### Changes to this file")[0]
    return [line for line in shown.splitlines() if not line.startswith("### ")]


def find_block(needle, haystack, start=0):
    for at in range(start, len(haystack) - len(needle) + 1):
        if haystack[at : at + len(needle)] == needle:
            return at
    return None


def span_of(packet, source):
    lines = shown_lines(packet)
    numbers = [int(m.group(1)) for m in map(NUMBERED.match, lines) if m]
    if numbers:
        return numbers[0], numbers[-1]
    wanted = [line.strip() for line in lines if line.strip()]
    kept = [(number, line.strip()) for number, line in enumerate(source.splitlines(), 1) if line.strip()]
    text = [line for _, line in kept]
    if not wanted:
        return None
    whole = find_block(wanted, text)
    if whole is not None:
        return kept[whole][0], kept[whole + len(wanted) - 1][0]
    edge = min(3, len(wanted))
    head = find_block(wanted[:edge], text)
    tail = find_block(wanted[-edge:], text, head or 0) if head is not None else None
    if tail is None:
        return None
    return kept[head][0], kept[tail + edge - 1][0]


@lru_cache(maxsize=None)
def source_at(repo, commit, path):
    done = subprocess.run(["git", "-C", str(clone_for(repo)), "show", f"{commit}:{path}"], capture_output=True, text=True, errors="replace")
    return done.stdout if done.returncode == 0 else ""


def finding_id(candidates, packet):
    if len(candidates) == 1:
        return candidates[0]["id"]
    gold = section(packet, "## Gold answer")
    matches = [f["id"] for f in candidates if f["body"].strip() == gold]
    return matches[0] if len(matches) == 1 else None


def model_name(set_name, subject):
    return BASE if subject.startswith("base") else f"adapter:{set_name}"


def record(row, entry, packet, candidates, source):
    split = row["split"].split("-n")[0]
    origin = {"set": row["set"], "split": row["split"], "index": int(row["index"])}
    common = {
        "commit": entry["commit"],
        "path": entry["path"],
        "severity": row.get("severity") or "",
        "evidence": row.get("evidence") or "",
        "note": row.get("note") or "",
        "reader": row["reader"],
        "origin": origin,
    }
    span = span_of(packet, source)
    gold = finding_id(candidates, packet) if entry["kind"] == "real" else None
    if row["subject"] == "label":
        if entry["kind"] == "real" and row["verdict"] in LABEL_VERDICTS and gold:
            verdict, contained = LABEL_VERDICTS[row["verdict"]]
            out = {"kind": "verdict", "subject": gold, "finding": gold, "line": entry["line"], "verdict": verdict, "contained": contained}
            if span and span[0] <= entry["line"] <= span[1]:
                out |= {"start": span[0], "end": span[1]}
            return out | common
        if entry["kind"] == "clean" and row["verdict"] == "has_bug" and span:
            key = f"missed:{row['set']}:{split}:{int(row['index'])}"
            return {"kind": "missed", "subject": key, "start": span[0], "end": span[1], "verdict": "valid", "contained": None, "text": row.get("note") or ""} | common
        if entry["kind"] == "clean" and row["verdict"] == "clean" and span:
            key = f"clean:{row['set']}:{split}:{int(row['index'])}"
            fields = ("commit", "path", "reader", "origin")
            return {"kind": "clean", "subject": key, "start": span[0], "end": span[1]} | {k: common[k] for k in fields}
        return None
    if row["verdict"] not in MODEL_VERDICTS or not span:
        return None
    text = section(packet, f"## Finding by {row['subject']} ")
    if not text:
        return None
    out = {
        "kind": "model",
        "subject": f"model:{row['set']}:{split}:{int(row['index'])}:{row['subject']}",
        "start": span[0],
        "end": span[1],
        "verdict": MODEL_VERDICTS[row["verdict"]],
        "contained": None,
        "text": text,
        "model": model_name(row["set"], row["subject"]),
    }
    if gold and out["verdict"] == "valid":
        out["finding"] = gold
        common["origin"] = origin | {"link": "same function as this finding; not confirmed to be the same defect"}
    return out | common


def labelled_findings():
    index = {}
    for path in GOLDEN.rglob("*.json"):
        pr = json.loads(path.read_text())
        for finding in pr.get("findings") or []:
            key = (pr["repo"], pr["number"], finding["commit"], finding["path"], finding["line"])
            index.setdefault(key, []).append(finding)
    return index


def inside(span, row):
    if "start" in row:
        return row["start"] <= span[1] and span[0] <= row["end"]
    return span[0] <= row["line"] <= span[1]


def without_contested_clean(rows, valid_findings):
    defects = [r for r in rows if r["kind"] != "clean" and r["verdict"] == "valid"] + valid_findings
    kept = []
    for row in rows:
        span = (row.get("start"), row.get("end"))
        if row["kind"] == "clean" and any(d["path"] == row["path"] and inside(span, d) for d in defects):
            continue
        kept.append(row)
    return kept


def sidecar(repo, number):
    return GOLDEN / repo / f"{number}.reads.jsonl"


def build():
    findings = labelled_findings()
    manifests, records, skipped = {}, {}, Counter()
    for row in load_verdicts():
        where = (row["set"], row["split"])
        if where not in manifests:
            lines = (REVIEW / row["set"] / row["split"] / "manifest.jsonl").read_text().splitlines()
            manifests[where] = {m["index"]: m for m in map(json.loads, lines)}
        entry = manifests[where][int(row["index"])]
        if not (GOLDEN / entry["repo"] / f"{entry['number']}.json").exists():
            skipped["not a labelled pull request"] += 1
            continue
        if "path" not in entry:
            skipped["not located"] += 1
            continue
        packet = (REVIEW / row["set"] / row["split"] / f"{int(row['index']):04d}.md").read_text()
        key = (entry["repo"], entry["number"], entry["commit"], entry["path"], entry["line"])
        made = record(row, entry, packet, findings.get(key, []), source_at(entry["repo"], entry["commit"], entry["path"]))
        if made is None:
            skipped[f"{entry['kind']} {row['subject'] if row['subject'] == 'label' else 'model'} {row['verdict']}"] += 1
            continue
        records.setdefault((entry["repo"], entry["number"]), []).append(made)
    for (repo, number), rows in records.items():
        valid = [f for (r, n, *_), group in findings.items() if (r, n) == (repo, number) for f in group if f["verdict"] == "valid"]
        kept = without_contested_clean(rows, valid)
        skipped["clean label clean, but the span has a defect"] += len(rows) - len(kept)
        records[(repo, number)] = kept
    return records, skipped


def append(records):
    written = 0
    for (repo, number), rows in sorted(records.items()):
        path = sidecar(repo, number)
        have = set(path.read_text().splitlines()) if path.exists() else set()
        new = []
        for row in rows:
            line = json.dumps(row, ensure_ascii=False)
            if line not in have:
                have.add(line)
                new.append(line)
        if new:
            with path.open("a") as handle:
                handle.write("".join(line + "\n" for line in new))
            written += len(new)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    records, skipped = build()
    rows = [row for group in records.values() for row in group]
    print(len(rows), "records for", len(records), "pull requests")
    print("  by kind and verdict:", dict(sorted(Counter((r["kind"], r.get("verdict", "")) for r in rows).items())))
    print("  model records linked to a finding:", sum("finding" in r for r in rows if r["kind"] == "model"))
    latest = {(r["kind"], r["subject"]): r for r in rows}
    print("  after latest-wins:", dict(sorted(Counter((r["kind"], r.get("verdict", "")) for r in latest.values()).items())))
    print("  skipped:", dict(sorted(skipped.items())))
    if args.write:
        print("appended", append(records), "lines")
