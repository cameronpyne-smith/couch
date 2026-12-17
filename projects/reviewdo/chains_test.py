from projects.reviewdo.chains import holders, judgements, latest, touches

PR = {
    "findings": [
        {"id": "a", "commit": "c1", "path": "src/a.cs", "line": 12, "body": "null here", "verdict": "valid"},
        {"id": "b", "commit": "c1", "path": "src/a.cs", "line": 40, "body": "style", "verdict": "invalid"},
        {"id": "c", "commit": "c1", "path": "src/a.cs", "line": 50, "body": "maybe", "verdict": "unclear"},
        {"id": "d", "commit": "c1", "path": "", "line": None, "body": "general", "verdict": "valid"},
    ]
}


def read(kind, subject, **fields):
    return {"kind": kind, "subject": subject, "commit": "c1", "path": "src/a.cs", **fields}


def labels(made):
    return sorted((j["label"], j["source"], j["text"]) for j in made)


def test_latest_keeps_the_last_line_per_kind_and_subject():
    rows = [read("verdict", "a", verdict="valid"), read("clean", "a"), read("verdict", "a", verdict="invalid")]
    assert [(r["kind"], r.get("verdict")) for r in latest(rows)] == [("verdict", "invalid"), ("clean", None)]


def test_findings_without_a_reader_keep_the_reply_verdict_and_unclear_ones_are_dropped():
    assert labels(judgements(PR, [])) == [("invalid", "review", "style"), ("valid", "review", "null here")]


def test_a_reader_verdict_replaces_the_reply_verdict():
    made = judgements(PR, [read("verdict", "a", finding="a", line=12, verdict="invalid", start=10, end=20)])
    assert labels(made) == [("invalid", "review", "null here"), ("invalid", "review", "style")]


def test_a_reader_calling_a_finding_unclear_removes_it():
    made = judgements(PR, [read("verdict", "a", finding="a", line=12, verdict="unclear")])
    assert labels(made) == [("invalid", "review", "style")]


def test_missed_and_clean_records_become_judgements_with_a_span():
    reads = [read("missed", "m1", start=5, end=9, text="leak"), read("clean", "k1", start=60, end=70)]
    made = [j for j in judgements({"findings": []}, reads)]
    assert [(j["label"], j["start"], j["end"], j["line"]) for j in made] == [("valid", 5, 9, None), ("clean", 60, 70, None)]


def test_a_valid_model_finding_linked_to_a_review_finding_is_left_out():
    reads = [
        read("model", "x", start=1, end=9, verdict="valid", text="same?", finding="a"),
        read("model", "y", start=1, end=9, verdict="valid", text="new bug"),
        read("model", "z", start=1, end=9, verdict="invalid", text="wrong"),
    ]
    assert labels(judgements({"findings": []}, reads)) == [("invalid", "model", "wrong"), ("valid", "model", "new bug")]


def symbol(start, end, changed=True, path="src/a.cs"):
    return {"path": path, "start": start, "end": end, "changed": changed}


def test_touches_needs_the_same_file_and_the_line_inside():
    line = {"path": "src/a.cs", "line": 12, "start": None, "end": None}
    assert touches(symbol(10, 12), line)
    assert not touches(symbol(13, 20), line)
    assert not touches(symbol(10, 12, path="src/b.cs"), line)


def test_touches_uses_overlap_when_there_is_only_a_span():
    span = {"path": "src/a.cs", "line": None, "start": 20, "end": 30}
    assert touches(symbol(30, 40), span)
    assert not touches(symbol(31, 40), span)


def test_holders_prefers_units_where_the_code_changed():
    units = [{"symbols": [symbol(1, 20, changed=False)]}, {"symbols": [symbol(1, 20)]}, {"symbols": [symbol(30, 40)]}]
    line = {"path": "src/a.cs", "line": 12, "start": None, "end": None}
    assert holders(units, line) == ([1], [0])
    assert holders(units, {**line, "line": 25}) == ([], [])
