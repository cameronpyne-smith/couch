import random

import pytest

from projects.ordo_enrich.compose import DUE, NOTHING, RECUR, START, compose, split_cores, tagged, written_split

ROW = {"task": "Pay the May invoice.", "difficulty": "low", "priority": "high", "minutes": 10}


@pytest.fixture
def composed():
    rng = random.Random(0)
    return [compose(ROW, rng) for _ in range(2000)]


def test_every_word_has_one_tag(composed):
    assert all(len(record["words"]) == len(record["tags"]) for record in composed)


def test_the_words_of_the_task_are_never_tagged(composed):
    for record in composed:
        untagged = " ".join(word for word, tag in zip(record["words"], record["tags"]) if tag == NOTHING).lower()
        assert "pay the may invoice" in untagged


def test_a_repeating_sentence_has_no_due_or_start(composed):
    for record in composed:
        assert (RECUR in record["tags"]) == (record["recur_kind"] != "")
        if record["recur_kind"]:
            assert DUE not in record["tags"] and START not in record["tags"]


def test_each_kind_of_phrase_is_one_unbroken_run(composed):
    for record in composed:
        runs = [tag for index, tag in enumerate(record["tags"]) if tag != NOTHING and (index == 0 or record["tags"][index - 1] != tag)]
        assert len(runs) == len(set(runs))


def test_phrases_appear_at_the_start_the_middle_and_the_end(composed):
    assert {record["layout"] for record in composed} == {"none", "start", "middle", "end"}
    middle = next(record for record in composed if record["layout"] == "middle")
    assert middle["tags"][0] == NOTHING and middle["tags"][-1] == NOTHING


def test_the_labels_come_from_the_task(composed):
    assert all((record["difficulty"], record["priority"], record["minutes"]) == ("low", "high", 10) for record in composed)


def test_a_written_sentence_is_tagged_from_its_marked_phrases():
    row = {"task": "From Monday, start the tax return due by the 31st", "due_phrase": "by the 31st", "start_phrase": "From Monday", "recur_phrase": "", "recur_kind": ""}
    assert tagged(row)["tags"] == [START, START, NOTHING, NOTHING, NOTHING, NOTHING, NOTHING, DUE, DUE, DUE]


def test_a_trap_sentence_has_no_tags():
    row = {"task": "Watch Friday Night Lights", "due_phrase": "", "start_phrase": "", "recur_phrase": "", "recur_kind": ""}
    assert set(tagged(row)["tags"]) == {NOTHING}


def test_no_task_is_in_two_splits():
    parts = split_cores(list(range(100)), random.Random(0))
    assert sorted(parts["train"] + parts["val"] + parts["test"]) == list(range(100))
    assert (len(parts["test"]), len(parts["val"]), len(parts["train"])) == (10, 10, 80)


def written(count):
    return [{"task": f"Renew pass {number} by friday", "due_phrase": "by friday", "start_phrase": "", "recur_phrase": "", "recur_kind": "", "group": "trap-mixed"} for number in range(count)]


def test_no_written_sentence_is_both_trained_on_and_held_out():
    added, held_out = written_split(written(40), random.Random(0), 3)
    assert len(held_out) == 4 and len(added) == 36 * 3
    assert not {row["task"] for row in added} & {row["task"] for row in held_out}


def test_a_written_training_sentence_carries_its_tags():
    added, _ = written_split(written(10), random.Random(0), 1)
    assert added[0]["tags"] == [NOTHING, NOTHING, NOTHING, DUE, DUE]


def test_a_phrase_no_calendar_can_resolve_is_left_untagged():
    row = {"task": "Hand over the notes before I go on leave", "due_phrase": "before I go on leave", "start_phrase": "", "recur_phrase": "", "recur_kind": "", "vague": True}
    assert set(tagged(row)["tags"]) == {NOTHING}


def test_a_repeat_no_calendar_can_resolve_has_no_kind():
    row = {"task": "Top up the float each payday", "due_phrase": "", "start_phrase": "", "recur_phrase": "each payday", "recur_kind": "every", "vague": True}
    assert tagged(row)["recur_kind"] == "" and set(tagged(row)["tags"]) == {NOTHING}


def test_a_sentence_with_one_resolvable_and_one_unresolvable_phrase_is_not_trained_on():
    rows = written(10) + [{"task": "From Monday draft the talk before the meetup", "due_phrase": "before the meetup", "start_phrase": "From Monday", "recur_phrase": "", "recur_kind": "", "vague": True}]
    added, held_out = written_split(rows, random.Random(0), 1)
    assert len(added) + len(held_out) == 10
