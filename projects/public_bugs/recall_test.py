import math
from pathlib import Path

from projects.public_bugs.recall import CANDIDATE_CHARS, Judge, agreement, answers, cache_path, candidate, is_break, mark, reader_items, same_rows, summary, table


def answer(text="reasoning", verdict=None, forced=False, p_no=0.5):
    return {"text": text, "verdict": verdict, "forced": forced, "p_no": p_no}


def row(kind, texts, verdicts, gold="the fix"):
    return {
        "kind": kind, "repo": "r", "number": 1, "gold": gold, "generated": texts[0], "verdict": verdicts[0], "forced": False, "p_no": 0.4, "p_no_greedy": 0.9,
        "samples": [{"text": t, "verdict": v, "forced": False, "p_no": 0.5} for t, v in zip(texts[1:], verdicts[1:])],
    }


def test_answers_put_the_greedy_answer_first_with_its_own_probability():
    listed = answers(row("real", ["g", "s0", "s1"], ["break", "no break", "none"]))
    assert [a["text"] for a in listed] == ["g", "s0", "s1"]
    assert listed[0]["p_no"] == 0.9


def test_the_written_verdict_decides_before_the_forced_read():
    assert is_break(answer(verdict="break", forced=True, p_no=0.9)) is True
    assert is_break(answer(verdict="no break", forced=True, p_no=0.1)) is False


def test_a_verdict_line_in_the_text_counts_when_none_was_stored():
    assert is_break(answer("thinking\n\nVerdict: break\n\nthe bug", verdict="none")) is True


def test_without_a_verdict_line_the_forced_read_decides():
    assert is_break(answer(verdict="none", forced=True, p_no=0.3)) is True
    assert is_break(answer(verdict="none", forced=True, p_no=0.7)) is False
    assert is_break(answer(verdict="none", forced=True, p_no=0.5)) is False


def test_an_answer_with_no_verdict_and_no_forced_read_is_unreadable():
    assert is_break(answer(verdict="none")) is None
    assert is_break(answer("no break found", verdict=None)) is False


def test_the_candidate_is_the_end_of_the_answer():
    text = "a" * CANDIDATE_CHARS + "Verdict: break\n\nthe bug"
    assert candidate(text).endswith("the bug") and len(candidate(text)) == CANDIDATE_CHARS
    assert candidate("  short  ") == "short"


def test_whole_reference_judgements_have_their_own_cache():
    assert cache_path(Path("run/answers-x.jsonl"), whole_reference=True) == Path("run/judgements-whole-x.jsonl")
    assert cache_path(Path("run/answers-x.jsonl")) == Path("run/judgements-x.jsonl")


def test_only_break_answers_on_buggy_rows_are_judged():
    asked = []

    def judge(reference, text):
        asked.append(text)
        return text == "right"

    rows = [row("real", ["wrong", "right", "right"], ["break", "no break", "break"]), row("clean", ["x", "y", "z"], ["break", "break", "no break"])]
    marks = mark(rows, rows, judge)
    assert asked == ["wrong", "right"]
    assert [m["breaks"] for m in marks] == [[True, False, True], [True, True, False]]
    assert [m["hits"] for m in marks] == [[False, False, True], [False, False, False]]
    assert [m["known"] for m in marks] == [m["hits"] for m in marks]


def test_a_match_to_any_listed_bug_is_a_hit_but_only_the_mined_fix_is_known():
    rows = [row("real", ["other", "mined", "neither"], ["break", "break", "break"])]
    split = [dict(rows[0], bugs=[{"source": "mined", "gold": "mined"}, {"source": "confirmed", "gold": "other"}])]
    marks = mark(rows, split, lambda reference, text: reference == text)
    assert marks[0]["hits"] == [True, True, False]
    assert marks[0]["known"] == [False, True, False]


def test_the_split_decides_the_kind_not_the_answers_file():
    rows = [row("clean", ["found", "x", "y"], ["break", "no break", "no break"])]
    split = [dict(rows[0], kind="real", bugs=[{"source": "confirmed", "gold": "found"}])]
    marks = mark(rows, split, lambda reference, text: reference == text)
    assert (marks[0]["kind"], marks[0]["mined"], marks[0]["hits"][0]) == ("real", False, True)


def test_only_a_match_to_a_bug_tagged_visible_is_seen():
    rows = [row("real", ["hidden", "shown", "neither"], ["break", "break", "break"])]
    split = [dict(rows[0], bugs=[{"source": "mined", "gold": "hidden", "reach": "needs-context"}, {"source": "confirmed", "gold": "shown", "reach": "visible"}])]
    marks = mark(rows, split, lambda reference, text: reference == text)
    assert marks[0]["hits"] == [True, True, False]
    assert marks[0]["seen"] == [False, True, False]
    assert (marks[0]["visible"], marks[0]["unfounded"]) == (True, False)


def test_a_row_is_unfounded_only_when_every_listed_bug_is_not_a_bug_or_elsewhere():
    rows = [row("real", ["a", "b", "c"], ["break", "no break", "no break"])]
    tags = [["not-a-bug", "elsewhere"], ["not-a-bug", "needs-context"], ["not-a-bug", None]]
    splits = [[dict(rows[0], bugs=[{"source": "mined", "gold": "x", "reach": tag} for tag in pair])] for pair in tags]
    assert [mark(rows, split, lambda reference, text: False)[0]["unfounded"] for split in splits] == [True, False, False]
    assert mark(rows, [dict(rows[0], kind="clean", bugs=[])], lambda reference, text: False)[0]["unfounded"] is False


def blank(kind, breaks, hits, known=None, mined=None, suspect=False, seen=None, unfounded=False):
    return {
        "kind": kind, "mined": kind == "real" if mined is None else mined, "suspect": suspect, "visible": seen is not None, "unfounded": unfounded,
        "breaks": breaks, "hits": hits, "known": hits if known is None else known, "seen": seen or [False] * len(breaks),
    }


def test_summary_counts_recall_at_one_and_three_and_noise():
    marks = [
        blank("real", [True, True, True], [True, False, False]),
        blank("real", [True, True, True], [False, False, True]),
        blank("real", [False, False, False], [False, False, False]),
        blank("real", [True, None, False], [False, False, False]),
        blank("clean", [True, True, False], [False, False, False]),
        blank("clean", [False, False, False], [False, False, False]),
    ]
    s = summary(marks)
    assert (s["recall_1"]["count"], s["recall_1"]["total"]) == (1, 4)
    assert (s["recall_k"]["count"], s["recall_k"]["total"]) == (2, 4)
    assert math.isclose(s["recall_k"]["error"], math.sqrt(0.25 / 4))
    assert (s["noise_greedy"]["count"], s["noise_greedy"]["total"]) == (1, 2)
    assert (s["noise_mean"]["total"], s["noise_mean"]["mean"]) == (2, 1.0)
    assert math.isclose(s["noise_mean"]["error"], math.sqrt(2) / math.sqrt(2))
    assert s["unreadable"] == 1


def test_summary_keeps_known_fix_recall_apart_and_leaves_suspect_rows_out_of_noise():
    marks = [
        blank("real", [True, True, True], [True, False, False], known=[False, False, False]),
        blank("real", [True, True, True], [True, False, False], mined=False),
        blank("clean", [True, True, True], [False, False, False], suspect=True),
        blank("clean", [False, False, False], [False, False, False]),
        blank("clean", [False, True, False], [False, False, False]),
    ]
    s = summary(marks)
    assert (s["recall_1"]["count"], s["recall_1"]["total"]) == (2, 2)
    assert (s["known_1"]["count"], s["known_1"]["total"]) == (0, 1)
    assert (s["noise_greedy"]["count"], s["noise_greedy"]["total"]) == (0, 2)


def test_summary_scores_visible_rows_apart_and_counts_unfounded_rows_as_clean():
    marks = [
        blank("real", [True, True, True], [True, True, False], seen=[False, True, False]),
        blank("real", [True, False, False], [False, False, False], seen=[False, False, False]),
        blank("real", [True, True, False], [True, False, False]),
        blank("real", [True, False, False], [False, False, False], unfounded=True),
        blank("clean", [False, False, False], [False, False, False]),
    ]
    s = summary(marks)
    assert (s["visible_1"]["count"], s["visible_k"]["count"], s["visible_k"]["total"]) == (0, 1, 2)
    assert (s["recall_1"]["count"], s["recall_1"]["total"]) == (2, 4)
    assert (s["noise_greedy"]["count"], s["noise_greedy"]["total"]) == (1, 2)


def test_a_split_without_tags_has_no_visible_rows():
    s = summary([blank("real", [True, True, True], [True, False, False]), blank("clean", [False, False, False], [False] * 3), blank("clean", [True, False, False], [False] * 3)])
    assert s["visible_1"] == {"count": 0, "total": 0, "rate": None, "error": None}
    assert "no rows" in table({"m": s})


def test_judge_asks_once_and_reads_its_cache_back(tmp_path):
    calls = []

    def decide(reference, text):
        calls.append((reference, text))
        return True

    path = tmp_path / "judgements-x.jsonl"
    assert Judge(path, decide)("ref", "x" * 2000 + "end") is True
    assert Judge(path, decide)("ref", "x" * 2000 + "end") is True
    assert calls == [("ref", "x" * (CANDIDATE_CHARS - 3) + "end")]
    assert Judge(path, decide)("other ref", "end") is True
    assert len(calls) == 2


def test_cache_sits_beside_the_answers():
    assert cache_path(Path("/a/answers-base-val-full.jsonl")).as_posix() == "/a/judgements-base-val-full.jsonl"


def test_same_rows_needs_the_same_functions_in_the_same_order():
    split = [{"kind": "real", "repo": "r", "number": 1, "gold": "a"}, {"kind": "clean", "repo": "r", "number": 2, "gold": "no break"}]
    assert same_rows([dict(s, generated="") for s in split], split)
    assert same_rows([dict(s, kind="clean", gold="old") for s in split], split)
    assert not same_rows(split[::-1], split)
    assert not same_rows(split[:1], split)


def test_agreement_splits_the_two_error_directions():
    rows = [{"gold": "fix", "samples": [{"text": "hit"}, {"text": "miss"}, {"text": "hit"}, {"text": "miss"}]}]
    items = reader_items(rows, {0: {"0": "match", "1": "no", "2": "no", "3": "match"}})
    assert items == [(0, 0, True), (0, 1, False), (0, 2, False), (0, 3, True)]
    counts = agreement(items, rows, lambda reference, text: text == "hit")
    assert counts == {"both match": 1, "both no": 1, "judge match, reader no": 1, "judge no, reader match": 1}
