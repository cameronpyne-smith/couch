from projects.reviewdo.scorer_rows import finding_of, held_out_repos, label_of, latest, prompt_of, split_rows, unique

PACKET = """# 0001 real owner/repo#7

- commit: `abc`

## Prompt the models saw

### src/a.cs
    1   int Add(int a, int b)
    2   {

### Changes to this file in the pull request
+ added

## Gold answer (the reviewer, or `no break found` for clean)

The sum overflows.

## Finding by base (p_refuse 0.1, verdict break)

It adds wrongly.
Verdict: break
Line 2 drops the carry.

## Finding by adapter (p_refuse 0.9)

Nothing here.
"""


def row(repo, number, source="model", answer="invalid", prompt="p"):
    return {"repo": repo, "number": number, "source": source, "answer": answer, "prompt": prompt}


def test_prompt_is_everything_the_model_saw_and_nothing_after():
    prompt = prompt_of(PACKET)
    assert prompt.startswith("### src/a.cs")
    assert prompt.endswith("+ added")


def test_finding_of_a_model_drops_the_verdict_line():
    assert finding_of(PACKET, "base") == "It adds wrongly.\nLine 2 drops the carry."


def test_finding_of_the_last_model_runs_to_the_end():
    assert finding_of(PACKET, "adapter") == "Nothing here."


def test_finding_of_the_label_is_the_gold_answer():
    assert finding_of(PACKET, "label") == "The sum overflows."


def test_finding_of_an_absent_model_is_none():
    assert finding_of(PACKET, "other") is None


def test_latest_keeps_the_last_verdict_for_a_function_and_subject():
    first = {"set": "s", "split": "v", "index": "3", "subject": "base", "verdict": "real"}
    second = first | {"verdict": "not_bug"}
    assert latest([first, second]) == {("s", "v", 3, "base"): second}


def test_labels_differ_for_models_and_the_reviewer():
    assert label_of("base", "real") == "valid"
    assert label_of("base", "not_bug") == "invalid"
    assert label_of("base", "truncated") is None
    assert label_of("label", "contained") == "valid"
    assert label_of("label", "needs_context") is None


def test_held_out_repos_cover_about_the_asked_share_of_model_rows():
    rows = [row(f"o/{n}", 1) for n in range(20)] + [row("o/reviewer-only", 1, source="reviewer")]
    held = held_out_repos(rows, share=0.25)
    assert len(held) == 5
    assert "o/reviewer-only" not in held


def test_bench_and_held_out_rows_never_reach_train():
    rows = [row("o/a", 1), row("o/a", 2), row("o/b", 1), row("o/b", 5, source="reviewer")]
    train, test = split_rows(rows, {("o/a", "2")}, {"o/b"})
    assert [(r["repo"], r["number"]) for r in train] == [("o/a", 1)]
    assert [(r["repo"], r["number"]) for r in test] == [("o/a", 2), ("o/b", 1)]


def test_unique_drops_repeats_of_a_prompt_with_the_same_answer():
    rows = [row("o/a", 1), row("o/a", 1), row("o/a", 1, answer="valid")]
    assert len(unique(rows)) == 2
