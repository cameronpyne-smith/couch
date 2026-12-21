import torch
from transformers import AutoTokenizer

from projects.encoder.benchmark import encode_batch, get_train_and_validation

tokeniser = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-68m")
rows = [
    {"sentence": "contains no wit , only labored gags ", "label": 0},
    {"sentence": "a joy ", "label": 1},
    {"sentence": "the film is slow but the ending earns it ", "label": 1},
]


def test_sst2_validation_has_872_rows_labelled_0_or_1():
    _, validation = get_train_and_validation("sst2")
    assert len(validation) == 872
    assert set(validation["label"]) == {0, 1}


def test_sst2_train_has_67349_rows_with_a_sentence_and_a_label():
    train, _ = get_train_and_validation("sst2")
    assert len(train) == 67349
    assert {"sentence", "label"} <= set(train.column_names)


def test_encode_batch_returns_one_row_of_ids_mask_and_label_per_input_row():
    input_ids, attention_mask, labels = encode_batch(tokeniser, rows)
    assert input_ids.shape[0] == 3
    assert attention_mask.shape == input_ids.shape
    assert labels.shape == (3,)
    assert labels.tolist() == [0, 1, 1]


def test_encode_batch_starts_every_row_with_the_classification_token():
    input_ids, _, _ = encode_batch(tokeniser, rows)
    assert input_ids[:, 0].tolist() == [tokeniser.cls_token_id] * 3


def test_encode_batch_masks_exactly_the_padding_positions():
    input_ids, attention_mask, _ = encode_batch(tokeniser, rows)
    assert (attention_mask == 0).any()
    assert torch.equal(attention_mask == 0, input_ids == tokeniser.pad_token_id)
