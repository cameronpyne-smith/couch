import argparse
import json
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from projects.pr_reviews.dataset import GOLDEN
from projects.pr_reviews.packets import clone_for

REVIEWDO = Path.home() / "code" / "reviewdo"
UNITS = Path.home() / "training-data" / "code" / "pr-reviews-chains" / "units"
LABELS = ("valid", "invalid", "clean")


def latest(reads):
    kept = {}
    for row in reads:
        kept[(row["kind"], row["subject"])] = row
    return list(kept.values())


def judgements(pr, reads):
    findings = {f["id"]: f for f in pr.get("findings") or []}
    made, read = [], set()
    for row in latest(reads):
        where = {"commit": row["commit"], "path": row["path"], "start": row.get("start"), "end": row.get("end")}
        if row["kind"] == "verdict":
            read.add(row["finding"])
            if row["verdict"] not in LABELS:
                continue
            text = findings.get(row["finding"], {}).get("body", "")
            made.append({**where, "label": row["verdict"], "line": row["line"], "text": text, "source": "review", "contained": row.get("contained")})
        elif row["kind"] == "missed":
            made.append({**where, "label": "valid", "line": None, "text": row["text"], "source": "reader"})
        elif row["kind"] == "model":
            if row["verdict"] not in LABELS or (row["verdict"] == "valid" and row.get("finding")):
                continue
            made.append({**where, "label": row["verdict"], "line": None, "text": row["text"], "source": "model"})
        elif row["kind"] == "clean":
            made.append({**where, "label": "clean", "line": None, "text": "", "source": "reader"})
    for finding in findings.values():
        if finding["id"] in read or finding.get("verdict") not in LABELS or not finding.get("path") or not finding.get("line"):
            continue
        where = {"commit": finding["commit"], "path": finding["path"], "start": None, "end": None}
        made.append({**where, "label": finding["verdict"], "line": finding["line"], "text": finding["body"], "source": "review"})
    return made


def touches(symbol, judgement):
    if symbol["path"] != judgement["path"]:
        return False
    if judgement["line"] is not None:
        return symbol["start"] <= judgement["line"] <= symbol["end"]
    return symbol["start"] <= judgement["end"] and judgement["start"] <= symbol["end"]


def holders(units, judgement):
    changed, shown = [], []
    for index, unit in enumerate(units):
        hits = [s for s in unit.get("symbols") or [] if touches(s, judgement)]
        if any(s.get("changed") for s in hits):
            changed.append(index)
        elif hits:
            shown.append(index)
    return changed, shown


def labelled():
    for path in sorted(GOLDEN.glob("*/*/*.json")):
        pr = json.loads(path.read_text())
        reads = path.with_name(f"{pr['number']}.reads.jsonl")
        rows = [json.loads(line) for line in reads.read_text().splitlines()] if reads.exists() else []
        yield pr, judgements(pr, rows)


def units_path(repo, number, commit):
    return UNITS / repo / str(number) / f"{commit}.jsonl"


def has_commit(clone, commit):
    return subprocess.run(["git", "-C", str(clone), "cat-file", "-e", f"{commit}^{{commit}}"], capture_output=True).returncode == 0


def cuts():
    wanted, skipped = [], Counter()
    for pr, made in labelled():
        clone = clone_for(pr["repo"])
        commits = sorted({j["commit"] for j in made if j["commit"]})
        if commits and not clone.exists():
            skipped["no clone"] += len(commits)
            continue
        for commit in commits:
            if not pr.get("base_sha") or not has_commit(clone, commit) or not has_commit(clone, pr["base_sha"]):
                skipped["commit not in the clone"] += 1
                continue
            wanted.append({"repo": pr["repo"], "number": pr["number"], "dir": str(clone), "base": pr["base_sha"], "head": commit})
    return wanted, skipped


def cut(job):
    out = units_path(job["repo"], job["number"], job["head"])
    log = out.with_suffix(".log")
    if out.exists() and log.exists() and log.read_text().startswith("rc=0"):
        return "kept"
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = tempfile.mkdtemp(prefix="index-", dir=UNITS)
    started = time.time()
    command = [str(REVIEWDO / "reviewdo"), "chains", "-dir", job["dir"], "-base", job["base"], "-head", job["head"]]
    command += ["-tools", str(REVIEWDO / "tools"), "-cache", cache]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=1800)
        out.write_text(done.stdout)
        log.write_text(f"rc={done.returncode} secs={time.time() - started:.1f}\n{done.stderr}")
        return "cut" if done.returncode == 0 else "failed"
    except subprocess.TimeoutExpired:
        log.write_text("rc=timeout\n")
        return "failed"
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def load_units(repo, number, commit):
    path = units_path(repo, number, commit)
    if not path.exists():
        return None
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def placed():
    rows = []
    for pr, made in labelled():
        for judgement in made:
            units = load_units(pr["repo"], pr["number"], judgement["commit"])
            if units is None:
                rows.append({**judgement, "repo": pr["repo"], "number": pr["number"], "where": "not cut", "units": []})
                continue
            changed, shown = holders(units, judgement)
            where = "changed code" if changed else "unchanged code shown" if shown else "no unit"
            rows.append({**judgement, "repo": pr["repo"], "number": pr["number"], "where": where, "units": changed or shown})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cut", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.cut:
        jobs, skipped = cuts()
        print(len(jobs), "cuts wanted;", dict(skipped))
        UNITS.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(args.workers) as pool:
            print(Counter(pool.map(cut, jobs)))
    counts = Counter((row["label"], row["where"]) for row in placed())
    for (label, where), count in sorted(counts.items()):
        print(f"{label:8} {where:22} {count}")
