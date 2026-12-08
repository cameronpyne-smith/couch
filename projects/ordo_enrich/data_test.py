import pytest
import torch

from model import ModelConfig
from projects.ordo_enrich.data import CLASSES, batch, class_ids, encode_example, hide_tokens, minutes_bucket, token_tags
from projects.ordo_enrich.loss import WEIGHTS, total_loss
from projects.ordo_enrich.model import Enricher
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


SHORT = {"ids": [5, 6, 7], "tags": [0, 1, 1], "classes": {"difficulty": 2, "recur_kind": 0}}
LONG = {"ids": [8, 9, 5, 6, 7], "tags": [3, 3, 0, 0, 0], "classes": {"recur_kind": 1}}


def test_a_batch_pads_every_row_to_its_longest_sentence():
    made = batch([SHORT, LONG])
    assert made["ids"].tolist() == [[5, 6, 7, 0, 0], [8, 9, 5, 6, 7]]


def test_keep_marks_exactly_the_real_tokens():
    assert batch([SHORT, LONG])["keep"].tolist() == [[True, True, True, False, False], [True] * 5]


def test_tags_are_ignored_exactly_where_there_is_padding():
    made = batch([SHORT, LONG])
    assert made["tags"].tolist() == [[0, 1, 1, -1, -1], [3, 3, 0, 0, 0]]
    assert ((made["tags"] == -1) == ~made["keep"]).all()


def test_a_missing_class_label_is_ignored_and_a_present_one_is_kept():
    classes = batch([SHORT, LONG])["classes"]
    assert classes["difficulty"].tolist() == [2, -1]
    assert classes["recur_kind"].tolist() == [0, 1]
    assert classes["priority"].tolist() == [-1, -1]


def test_a_batch_runs_through_the_model_and_the_loss():
    made = batch([SHORT, LONG])
    model = Enricher(ModelConfig(vocab_size=10, block_size=8, n_layer=1, n_head=2, n_embedding_dimension=8), {name: len(values) for name, values in CLASSES.items()})
    total, parts = total_loss(*model(made["ids"], made["keep"]), made["tags"], made["classes"], WEIGHTS)
    assert torch.isfinite(total)
    assert parts["priority"].item() == 0.0


def test_hiding_no_tokens_changes_nothing():
    made = batch([SHORT, LONG])
    assert hide_tokens(made["ids"], made["keep"], 0.0).equal(made["ids"])


def test_hiding_every_token_leaves_padding_alone():
    made = batch([SHORT, LONG])
    assert hide_tokens(made["ids"], made["keep"], 1.0).tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]


def test_hiding_some_tokens_hides_about_that_share():
    torch.manual_seed(0)
    ids = torch.full((50, 40), 7)
    hidden = hide_tokens(ids, torch.ones(50, 40, dtype=torch.bool), 0.1) == 1
    assert 0.07 < hidden.float().mean().item() < 0.13
