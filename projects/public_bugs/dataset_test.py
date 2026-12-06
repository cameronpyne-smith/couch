from projects.public_bugs.dataset import PORCELAIN_HEADER, apply_confirmed, changed_lines

HUNK = "@@ -10,4 +10,5 @@ def f():\n context\n-removed\n+added one\n+added two\n context\n context"


def test_changed_lines_are_new_side_numbers_of_added_lines():
    assert changed_lines([HUNK]) == [11, 12]


def test_changed_lines_skips_hunks_with_only_removals():
    assert changed_lines(["@@ -3,2 +3,1 @@\n keep\n-gone"]) == []


def test_porcelain_header_reads_sha_and_original_line():
    match = PORCELAIN_HEADER.match("a" * 40 + " 17 42 3")
    assert match.group(1) == "a" * 40
    assert int(match.group(2)) == 17


def mined_row():
    return {"repo": "r", "commit": "c1", "path": "a.ts", "line": "7", "kind": "real", "fix_pr": "9", "fix_commit": "f1", "gold": "mined fix", "answer": "mined fix"}


def clean_row():
    return {"repo": "r", "commit": "c2", "path": "b.ts", "line": 3, "kind": "clean", "gold": "no break", "answer": "no break"}


def entry(row, status, fix_commit=""):
    return {"repo": row["repo"], "commit": row["commit"], "path": row["path"], "line": row["line"], "status": status, "fix_commit": fix_commit, "claim": "the fault"}


def fake_gold(repo, fix_commit, path, claim):
    return f"{fix_commit}: {claim}"


def test_a_confirmed_fix_is_listed_after_the_mined_one():
    rows = apply_confirmed([mined_row()], [entry(mined_row(), "fixed", "f2"), entry(mined_row(), "fixed", "f1")], fake_gold)
    assert [(bug["source"], bug["fix_commit"]) for bug in rows[0]["bugs"]] == [("mined", "f1"), ("confirmed", "f2")]
    assert (rows[0]["kind"], rows[0]["gold"], rows[0]["suspect"]) == ("real", "mined fix", False)


def test_a_clean_row_with_a_confirmed_fix_becomes_a_buggy_row():
    rows = apply_confirmed([clean_row()], [entry(clean_row(), "fixed", "f2")], fake_gold)
    assert (rows[0]["kind"], rows[0]["gold"], rows[0]["answer"]) == ("real", "f2: the fault", "f2: the fault")


def test_an_unfixed_finding_only_marks_the_row_suspect():
    rows = apply_confirmed([clean_row()], [entry(clean_row(), "unfixed")], fake_gold)
    assert (rows[0]["kind"], rows[0]["bugs"], rows[0]["suspect"], rows[0]["gold"]) == ("clean", [], True, "no break")


def test_applying_twice_changes_nothing_and_removing_an_entry_restores_the_row():
    confirmed = [entry(clean_row(), "fixed", "f2")]
    once = apply_confirmed([clean_row(), mined_row()], confirmed, fake_gold)
    assert apply_confirmed(once, confirmed, fake_gold) == once
    restored = apply_confirmed(once, [], fake_gold)
    assert (restored[0]["kind"], restored[0]["gold"], restored[0]["bugs"]) == ("clean", "no break", [])


def test_a_built_row_without_a_gold_field_uses_its_answer_as_the_mined_reference():
    row = {key: value for key, value in mined_row().items() if key != "gold"}
    rows = apply_confirmed([row], [], fake_gold)
    assert rows[0]["bugs"][0]["gold"] == "mined fix"
