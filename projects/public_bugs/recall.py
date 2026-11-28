import argparse
import hashlib
import json
import math
import random
import statistics
import time
from pathlib import Path

from finetune.sft import load_examples
from finetune.verdict import parse_verdict
from projects.pr_reviews.generate_eval import is_no_break
from projects.pr_reviews.judge import match
from projects.pr_reviews.traces import BREAK, NO_BREAK, VERDICT
from projects.public_bugs.pairs import KEYS, MATCH, load_verdicts

CHOICES = (BREAK, NO_BREAK)
TOP = 3
CANDIDATE_CHARS = 1500


def answers(row):
    greedy = {"text": row["generated"], "verdict": row.get("verdict"), "forced": row.get("forced", False), "p_no": row.get("p_no_greedy", row["p_no"])}
    samples = [{"text": s["text"], "verdict": s.get("verdict"), "forced": s.get("forced", False), "p_no": s["p_no"]} for s in row.get("samples", [])]
    return [greedy] + samples


def is_break(answer):
    verdict = answer["verdict"] if answer["verdict"] in CHOICES else parse_verdict(answer["text"], VERDICT, CHOICES)
    if verdict is not None:
        return verdict == BREAK
    if is_no_break(answer["text"]):
        return False
    if answer["forced"]:
        return answer["p_no"] < 0.5
    return None


def candidate(text):
    return text.strip()[-CANDIDATE_CHARS:]


def cache_path(answers_path, whole_reference=False):
    return answers_path.with_name("judgements-" + ("whole-" if whole_reference else "") + answers_path.name.removeprefix("answers-"))


def whole_match(reference, text):
    return match(reference, text, reference_chars=None)


def cache_key(reference, text):
    return hashlib.sha256(json.dumps([reference, text]).encode()).hexdigest()


class Judge:
    def __init__(self, path, decide=match):
        self.path = path
        self.decide = decide
        self.known = {}
        self.calls = 0
        if path.exists():
            for row in load_examples(path):
                self.known[row["key"]] = row["match"]

    def __call__(self, reference, text):
        key = cache_key(reference, candidate(text))
        if key not in self.known:
            self.known[key] = bool(self.decide(reference, candidate(text)))
            self.calls += 1
            with self.path.open("a") as handle:
                handle.write(json.dumps({"key": key, "match": self.known[key]}) + "\n")
        return self.known[key]


def mark(rows, judge, top=TOP):
    marks = []
    for row in rows:
        chosen = answers(row)[:top]
        assert len(chosen) == top, (row["repo"], row["number"], len(chosen))
        breaks = [is_break(answer) for answer in chosen]
        hits = [bool(broken) and row["kind"] == "real" and judge(row["gold"], answer["text"]) for broken, answer in zip(breaks, chosen)]
        marks.append({"kind": row["kind"], "breaks": breaks, "hits": hits})
    return marks


def share(count, total):
    rate = count / total
    return {"count": count, "total": total, "rate": rate, "error": math.sqrt(rate * (1 - rate) / total)}


def summary(marks):
    real = [m for m in marks if m["kind"] == "real"]
    clean = [m for m in marks if m["kind"] == "clean"]
    per_clean = [sum(bool(b) for b in m["breaks"]) for m in clean]
    return {
        "recall_1": share(sum(m["hits"][0] for m in real), len(real)),
        "recall_k": share(sum(any(m["hits"]) for m in real), len(real)),
        "noise_greedy": share(sum(bool(m["breaks"][0]) for m in clean), len(clean)),
        "noise_mean": {"total": sum(per_clean), "rows": len(clean), "mean": statistics.mean(per_clean), "error": statistics.stdev(per_clean) / math.sqrt(len(clean))},
        "unreadable": sum(b is None for m in marks for b in m["breaks"]),
    }


def same_rows(rows, split):
    keys = KEYS + ("gold",)
    return len(rows) == len(split) and all(all(r[key] == s[key] for key in keys) for r, s in zip(rows, split))


def format_share(value):
    return f"{value['rate']:.3f} ({value['count']}/{value['total']}) ± {value['error']:.3f}"


def table(summaries):
    header = f"| model | recall@1 | recall@{TOP} | clean greedy break | break answers per clean row (of {TOP}) | unreadable |"
    lines = [header, "|" + "---|" * 6]
    for name, s in summaries.items():
        noise = s["noise_mean"]
        lines.append(
            f"| {name} | {format_share(s['recall_1'])} | {format_share(s['recall_k'])} | {format_share(s['noise_greedy'])}"
            f" | {noise['mean']:.2f} ({noise['total']}/{noise['rows']}) ± {noise['error']:.2f} | {s['unreadable']} |"
        )
    return "\n".join(lines)


def reader_items(rows, verdicts):
    items = []
    for index, marks in sorted(verdicts.items()):
        for k, mark in sorted(marks.items(), key=lambda item: int(item[0])):
            items.append((index, int(k), mark == MATCH))
    return items


def agreement(items, rows, judge):
    counts = {"both match": 0, "both no": 0, "judge match, reader no": 0, "judge no, reader match": 0}
    for index, k, reader in items:
        local = judge(rows[index]["gold"], rows[index]["samples"][k]["text"])
        if local == reader:
            counts["both match" if local else "both no"] += 1
        else:
            counts["judge match, reader no" if local else "judge no, reader match"] += 1
    return counts


def run_table(args):
    split = load_examples(args.split)
    summaries = {}
    for named in args.answers:
        name, path = named.split("=", 1)
        path = Path(path)
        rows = load_examples(path)
        assert same_rows(rows, split), f"{path} is not on {args.split}"
        judge = Judge(cache_path(path, args.whole_reference), whole_match if args.whole_reference else match)
        started = time.time()
        summaries[name] = summary(mark(rows, judge))
        print(f"{name}: {judge.calls} new judgements in {time.time() - started:.0f} s, cache {judge.path}", flush=True)
    real = sum(r["kind"] == "real" for r in split)
    print(f"{real} buggy rows, {len(split) - real} clean rows")
    print(table(summaries))


def run_check(args):
    rows = load_examples(args.answers)
    items = reader_items(rows, load_verdicts(args.verdicts))
    print(f"{len(items)} reader judgements, {sum(reader for _, _, reader in items)} match")
    if args.sample and args.sample < len(items):
        items = sorted(random.Random(0).sample(items, args.sample))
    judge = Judge(cache_path(args.answers, args.whole_reference), whole_match if args.whole_reference else match)
    started = time.time()
    counts = agreement(items, rows, judge)
    agreed = counts["both match"] + counts["both no"]
    print(f"{judge.calls} new judgements in {time.time() - started:.0f} s, cache {judge.path}")
    print(f"sample {len(items)}, reader match {sum(reader for _, _, reader in items)}, agreement {agreed}/{len(items)} = {agreed / len(items):.3f}")
    for name, count in counts.items():
        print(f"  {name}: {count}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("table", help="recall and noise for each answers file, judged against the known fix")
    measure.add_argument("--split", type=Path, required=True, help="the split the answers were generated on; rows must match it in order")
    measure.add_argument("answers", nargs="+", help="NAME=PATH of an answers file")
    check = commands.add_parser("check", help="agreement of the local judge with reader verdicts on the same answers")
    check.add_argument("--answers", type=Path, required=True)
    check.add_argument("--verdicts", type=Path, nargs="+", required=True)
    check.add_argument("--sample", type=int, help="judge a fixed random sample of this many reader judgements")
    for command in (measure, check):
        command.add_argument("--whole-reference", action="store_true", help="show the judge the whole known fix instead of its first 1,500 characters")
    args = parser.parse_args()
    if args.command == "table":
        run_table(args)
    else:
        run_check(args)
