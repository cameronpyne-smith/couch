import json

from collections import Counter

from projects.reviewdo.rows import answer, commit_rows, constant, finding, matched, pick, quote, system_text, title

GO = "const ChainNote = `One chain.\n\n`\n\nconst UnitPrompt = `State the contract.\n\nSeverity: major.`\n"

TEXT = """## Changed code

### Save in src/a.cs lines 10-13
   10   void Save() {
   11 +     store.Write(item);
      -     store.Write(old);
   12   }

## Signatures of code the changed code uses

### Write in src/store.cs lines 11-11
   11   void Write(Item item);
"""


def unit(kind="chain", role="entry", size=1000, symbols=None, text=TEXT):
    return {"kind": kind, "role": role, "bytes": size, "text": text, "symbols": symbols or [{"path": "src/a.cs", "start": 10, "end": 13, "changed": True}]}


def judgement(label="valid", line=11, text="Write can throw. The lock is never released.", path="src/a.cs"):
    return {"commit": "c1", "path": path, "start": None, "end": None, "label": label, "line": line, "text": text, "source": "review"}


def test_the_system_text_is_the_chain_note_followed_by_the_unit_prompt():
    assert constant(GO, "ChainNote") == "One chain.\n\n"
    assert system_text(GO) == "One chain.\n\nState the contract.\n\nSeverity: major."


def test_quote_reads_the_numbered_line_under_the_header_of_that_path():
    assert quote(TEXT, "src/a.cs", 11) == "store.Write(item);"
    assert quote(TEXT, "src/store.cs", 11) == "void Write(Item item);"


def test_quote_is_missing_when_the_line_is_not_shown():
    assert quote(TEXT, "src/a.cs", 40) is None
    assert quote(TEXT, "src/other.cs", 11) is None


def test_title_is_the_first_sentence_cut_to_length():
    assert title("Write can throw. The lock is never released.") == "Write can throw."
    assert len(title("word " * 60)) == 80


def test_a_finding_carries_every_field_of_the_schema():
    made = finding(judgement(), TEXT)
    assert list(made) == ["path", "line", "quote", "title", "severity", "body"]
    assert made["quote"] == "store.Write(item);"


def test_a_finding_without_a_line_is_dropped():
    assert finding(judgement(line=None), TEXT) is None


def test_pick_prefers_entry_chains_then_other_chains_then_residuals_and_never_plain_units():
    units = [unit("plain"), unit("residual", None), unit("chain", "users"), unit("chain", "entry"), unit("chain", "entry", 500)]
    assert pick(units, [0, 1, 2, 3, 4]) == [4, 3]
    assert pick(units, [0, 1, 2]) == [2, 1]
    assert pick(units, [0]) == []


def test_answer_is_the_review_schema_with_repeats_removed():
    made = finding(judgement(), TEXT)
    assert json.loads(answer([made, made])) == {"contracts": [], "findings": [made]}
    assert json.loads(answer([])) == {"contracts": [], "findings": []}


def test_a_unit_is_a_bug_row_a_clean_row_or_left_out():
    other = [{"path": "src/b.cs", "start": 1, "end": 5, "changed": True}]
    wrong = [{"path": "src/c.cs", "start": 1, "end": 5, "changed": True}]
    read = [{"path": "src/d.cs", "start": 1, "end": 5, "changed": True}]
    units = [unit(), unit(size=2000), unit(size=3000), unit(symbols=other), unit(symbols=wrong), unit(symbols=read), unit("plain", None, symbols=other)]
    made = [judgement(), judgement("invalid", 3, "style", "src/c.cs"), {**judgement("clean", None, "", "src/d.cs"), "start": 1, "end": 5}]
    bugs, clean, spare = commit_rows("S", units, made, {"repo": "r"}, Counter())
    assert [(r["index"], r["label"]) for r in bugs] == [(0, "bug"), (1, "bug")]
    assert [(r["index"], r["clean"]) for r in clean] == [(4, "invalid only"), (5, "reader")]
    assert [r["index"] for r in spare] == [3]
    assert bugs[0]["prompt"] == "\n" + TEXT and bugs[0]["system"] == "S"


def test_unlabelled_rows_are_drawn_to_match_the_sizes_of_the_bug_rows():
    bugs = [{"bytes": 1000}, {"bytes": 1500}, {"bytes": 9000}]
    clean = [{"bytes": 2000}]
    spare = [{"bytes": size, "id": n} for n, size in enumerate([500, 600, 700, 8500, 8600, 30000])]
    drawn = matched(bugs, clean, spare, 0)
    assert sorted(item["bytes"] // 4000 for item in drawn) == [0, 2]
