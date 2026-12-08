import pytest

from projects.ordo_enrich.data import class_ids, encode_example, minutes_bucket, token_tags
from tokeniser import BytePairTokeniser

SENTENCES = ["pay sam on friday", "pay tax by friday", "pay the vet friday", "call sam by friday"]
WORDS = ["pay", "vets", "by", "friday"]
TAGS = ["O", "O", "due", "due"]


@pytest.fixture
def tokeniser():
    return BytePairTokeniser(SENTENCES, 12)


def test_every_token_has_one_tag(tokeniser):
    ids, tag_ids = token_tags(WORDS, TAGS, tokeniser)
    assert len(ids) == len(tag_ids)


def test_every_token_of_a_word_inherits_the_tag_of_the_word(tokeniser):
    pieces = len(tokeniser.encode_word("friday")) + len(tokeniser.encode_word("by"))
    assert len(tokeniser.encode_word("vets")) > 1
    _, tag_ids = token_tags(WORDS, TAGS, tokeniser)
    assert tag_ids == [0] * (len(tag_ids) - pieces) + [1] * pieces


def test_each_tag_has_its_own_id(tokeniser):
    _, tag_ids = token_tags(["friday", "friday", "friday", "friday"], ["O", "due", "start", "recur"], tokeniser)
    assert tag_ids == [0, 1, 2, 3]


def test_the_ids_decode_to_the_sentence(tokeniser):
    ids, _ = token_tags(WORDS, TAGS, tokeniser)
    assert tokeniser.decode(ids) == "pay vets by friday"


def test_minutes_fall_into_the_bucket_at_or_above_them():
    assert [minutes_bucket(minutes) for minutes in (0, 5, 15, 16, 45, 60, 90, 120, 180, 181, 480)] == [0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]


def test_class_labels_become_ids():
    row = {"difficulty": "medium", "priority": "high", "minutes": 30, "recur_kind": "after"}
    assert class_ids(row) == {"difficulty": 1, "priority": 2, "minutes": 2, "recur_kind": 2}


def test_a_missing_class_label_is_left_out():
    assert class_ids({"difficulty": None, "priority": None, "minutes": None, "recur_kind": "every"}) == {"recur_kind": 1}


def test_an_example_holds_ids_tags_and_classes(tokeniser):
    row = {"words": WORDS, "tags": TAGS, "difficulty": "low", "priority": "normal", "minutes": 10, "recur_kind": ""}
    example = encode_example(row, tokeniser)
    assert len(example["ids"]) == len(example["tags"])
    assert example["classes"] == {"difficulty": 0, "priority": 1, "minutes": 1, "recur_kind": 0}
