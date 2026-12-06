from projects.public_bugs.validate import finding_id, merge, new_confirmed, packets, unmatched


def example(line=7, **extra):
    return {"repo": "r", "commit": "c", "path": "a.ts", "line": line, "kind": "real", "number": 1, "gold": "fix", "prompt": "the code", "fix_commit": "f1"} | extra


def answered(texts):
    return {"repo": "r", "number": 1, "generated": texts[0], "verdict": "break", "p_no": 0.1, "samples": [{"text": text, "verdict": "break", "p_no": 0.1} for text in texts[1:]]}


def test_unmatched_keeps_break_answers_the_judge_did_not_match_once_each():
    found = unmatched([answered(["hit", "miss", "miss"])], [example()], lambda reference, text: text == "hit")
    assert [entry["text"] for entry in found.values()] == ["miss"]
    assert list(found) == [finding_id(example(), "miss")]


def test_the_same_text_on_another_function_is_another_finding():
    assert finding_id(example(7), "x") != finding_id(example(8), "x")
    assert finding_id(example(7), "x") == finding_id(example("7"), "  x ")


def test_packets_group_findings_by_function():
    findings = {"a": example() | {"text": "one"}, "b": example() | {"text": "two"}, "c": example(9) | {"text": "three"}}
    examples = {("r", "c", "a.ts", "7"): example(), ("r", "c", "a.ts", "9"): example(9)}
    texts = packets(findings, examples, header=True)
    assert len(texts) == 2
    assert texts[0].startswith("repo: r\nclone: ") and "# Finding a\n\none" in texts[0] and "# Finding b\n\ntwo" in texts[0]
    assert not packets(findings, examples, header=False)[0].startswith("repo")


def ledger_entry(identity, **extra):
    return {"id": identity, **{key: example()[key] for key in ("repo", "commit", "path", "line")}, "text": "t", "shown": None, "repository": None, "fix_commit": "", "claim": "", "evidence": ""} | extra


def test_merge_records_both_reads_and_resolves_the_fixing_commit():
    ledger = {"a": ledger_entry("a")}
    merge(ledger, [{"id": "a", "label": "depends", "claim": "short"}], resolve=None)
    assert (ledger["a"]["shown"], ledger["a"]["claim"]) == ("depends", "short")
    merge(ledger, [{"id": "a", "label": "fixed-later", "claim": "better", "commit": "abc1234", "evidence": "subject"}], resolve=lambda repo, commit: commit + "-full")
    assert (ledger["a"]["repository"], ledger["a"]["fix_commit"], ledger["a"]["claim"]) == ("fixed-later", "abc1234-full", "better")


def test_new_confirmed_skips_the_mined_fix_and_entries_already_decided():
    ledger = {
        "a": ledger_entry("a", repository="fixed-later", fix_commit="f1"),
        "b": ledger_entry("b", repository="fixed-later", fix_commit="f2", claim="other"),
        "c": ledger_entry("c", repository="fixed-later", fix_commit="f2"),
        "d": ledger_entry("d", repository="fixed-later", fix_commit="f3"),
        "e": ledger_entry("e", repository="real", claim="no fix"),
        "f": ledger_entry("f", repository="not-real"),
    }
    decided = [{"repo": "r", "commit": "c", "path": "a.ts", "line": 7, "status": "rejected", "fix_commit": "f3"}]
    added = new_confirmed(ledger, [example()], decided, "2026-12-06")
    assert [(entry["status"], entry["fix_commit"], entry["findings"]) for entry in added] == [("fixed", "f2", ["b", "c"]), ("unfixed", "", ["e"])]
