from projects.reviewdo.reads import find_block, inside, without_contested_clean, finding_id, model_name, record, section, span_of

PACKET = """# 0003 real owner/repo#7

## Prompt the models saw

System: review

````
### src/a.cs
    void Run()
    {
        Go();
    }

### Changes to this file in the pull request
+        Go();
````

## Gold answer (the reviewer or the later fix)

Go can throw here

## Finding by adapter (p_refuse 0.100)

Run never checks the result
"""

SOURCE = "class A\n{\n    void Run()\n    {\n        Go();\n    }\n}\n"
ENTRY = {"kind": "real", "repo": "owner/repo", "number": 7, "commit": "abc", "path": "src/a.cs", "line": 5}
FINDING = {"id": "T1", "body": "Go can throw here"}


def row(subject, verdict):
    return {"set": "s", "split": "val-n600", "index": "3", "subject": subject, "verdict": verdict, "reader": "r", "note": "why", "evidence": "", "severity": None}


def test_section_stops_at_the_next_heading():
    assert section(PACKET, "## Gold answer") == "Go can throw here"
    assert section(PACKET, "## Finding by adapter ") == "Run never checks the result"
    assert section(PACKET, "## Finding by base ") is None


def test_span_reads_line_numbers_when_the_prompt_has_them():
    numbered = PACKET.replace("    void Run()", "   12       void Run()").replace("    }\n\n###", "   15       }\n\n###")
    assert span_of(numbered, "") == (12, 15)


def test_span_finds_an_unnumbered_function_in_the_file():
    assert span_of(PACKET, SOURCE) == (3, 6)


def test_span_falls_back_to_the_first_and_last_lines():
    longer = SOURCE.replace("        Go();\n", "        Go();\n        More();\n")
    assert span_of(PACKET.replace("    {\n        Go();", "    {\n        Other();\n        Go();"), longer) is None
    elided = "class A\n{\n" + "\n".join(f"    void F{n}()" for n in range(8)) + "\n}\n"
    packet = PACKET.replace("    void Run()\n    {\n        Go();\n    }", "\n".join(f"    void F{n}()" for n in (0, 1, 2, 9, 5, 6, 7)))
    assert span_of(packet, elided) == (3, 10)


def test_span_is_none_when_the_function_is_not_in_the_file():
    assert span_of(PACKET, "nothing here\n") is None


def test_find_block_starts_where_asked():
    assert find_block(["a"], ["a", "b", "a"], 1) == 2
    assert find_block(["c"], ["a", "b"]) is None


def test_finding_id_uses_the_gold_answer_to_choose_between_findings_on_one_line():
    other = {"id": "T2", "body": "something else"}
    assert finding_id([FINDING], PACKET) == "T1"
    assert finding_id([other, FINDING], PACKET) == "T1"
    assert finding_id([other, other], PACKET) is None


def test_model_name_keeps_the_set_for_adapters():
    assert model_name("s", "base600") == "Qwen/Qwen3.8-27B"
    assert model_name("s", "adapter") == "adapter:s"


def test_a_contained_label_becomes_a_valid_verdict_on_the_finding():
    made = record(row("label", "contained"), ENTRY, PACKET, [FINDING], SOURCE)
    assert (made["kind"], made["subject"], made["finding"], made["verdict"], made["contained"]) == ("verdict", "T1", "T1", "valid", True)
    assert (made["line"], made["start"], made["end"]) == (5, 3, 6)
    assert made["origin"] == {"set": "s", "split": "val-n600", "index": 3}


def test_needs_context_and_invalid_labels():
    assert record(row("label", "needs_context"), ENTRY, PACKET, [FINDING], SOURCE)["contained"] is False
    made = record(row("label", "invalid"), ENTRY, PACKET, [FINDING], SOURCE)
    assert (made["verdict"], made["contained"]) == ("invalid", None)


def test_a_label_without_a_matching_finding_is_dropped():
    assert record(row("label", "contained"), ENTRY, PACKET, [], SOURCE) is None


def test_a_defect_on_a_clean_function_becomes_a_missed_record():
    made = record(row("label", "has_bug"), ENTRY | {"kind": "clean"}, PACKET, [], SOURCE)
    assert (made["kind"], made["subject"], made["verdict"], made["text"]) == ("missed", "missed:s:val:3", "valid", "why")
    assert "finding" not in made and "line" not in made


def test_a_refuted_model_finding_carries_the_text_and_no_link():
    made = record(row("adapter", "not_bug"), ENTRY, PACKET, [FINDING], SOURCE)
    assert (made["kind"], made["verdict"], made["model"], made["text"]) == ("model", "invalid", "adapter:s", "Run never checks the result")
    assert made["subject"] == "model:s:val:3:adapter"
    assert "finding" not in made


def test_a_confirmed_model_finding_on_a_real_function_is_linked_and_says_how():
    made = record(row("adapter", "real"), ENTRY, PACKET, [FINDING], SOURCE)
    assert made["finding"] == "T1"
    assert "same function" in made["origin"]["link"]


def test_a_confirmed_model_finding_on_a_clean_function_has_no_link():
    made = record(row("adapter", "real"), ENTRY | {"kind": "clean"}, PACKET, [], SOURCE)
    assert made["verdict"] == "valid" and "finding" not in made


def test_declined_and_truncated_answers_make_no_record():
    assert record(row("adapter", "declined"), ENTRY, PACKET, [FINDING], SOURCE) is None
    assert record(row("adapter", "truncated"), ENTRY, PACKET, [FINDING], SOURCE) is None


def test_a_model_finding_missing_from_the_packet_makes_no_record():
    assert record(row("base", "not_bug"), ENTRY, PACKET, [FINDING], SOURCE) is None


def test_a_verdict_drops_the_span_when_the_finding_line_is_outside_it():
    made = record(row("label", "contained"), ENTRY | {"line": 40}, PACKET, [FINDING], SOURCE)
    assert made["line"] == 40 and "start" not in made and "end" not in made


def test_a_confirmed_clean_function_becomes_a_clean_record_without_a_verdict():
    made = record(row("label", "clean"), ENTRY | {"kind": "clean"}, PACKET, [], SOURCE)
    assert made == {"kind": "clean", "subject": "clean:s:val:3", "start": 3, "end": 6, "commit": "abc", "path": "src/a.cs", "reader": "r", "origin": {"set": "s", "split": "val-n600", "index": 3}}


def test_a_clean_label_on_a_real_function_makes_no_record():
    assert record(row("label", "clean"), ENTRY, PACKET, [FINDING], SOURCE) is None


def test_inside_uses_the_span_when_there_is_one_and_the_line_otherwise():
    assert inside((3, 6), {"start": 6, "end": 9}) and not inside((3, 6), {"start": 7, "end": 9})
    assert inside((3, 6), {"line": 3}) and not inside((3, 6), {"line": 7})


def test_clean_is_dropped_when_its_span_has_a_defect():
    clean = {"kind": "clean", "path": "a", "start": 3, "end": 6}
    missed = {"kind": "missed", "verdict": "valid", "path": "a", "start": 3, "end": 6}
    refuted = {"kind": "model", "verdict": "invalid", "path": "a", "start": 3, "end": 6}
    elsewhere = {"kind": "model", "verdict": "valid", "path": "b", "start": 3, "end": 6}
    assert without_contested_clean([clean, refuted, elsewhere], []) == [clean, refuted, elsewhere]
    assert without_contested_clean([clean, missed], []) == [missed]
    assert without_contested_clean([clean], [{"path": "a", "line": 5, "verdict": "valid"}]) == []
    assert without_contested_clean([clean], [{"path": "a", "line": 9, "verdict": "valid"}]) == [clean]
