import datasets
import copy

import pytest
import torch
from transformers import AutoModel, AutoTokenizer

from projects.encoder.benchmark import TASKS, Classifier, accuracy, encode_batch, get_train_and_validation, learning_rate_multiplier, train_pass, train_step, working_score

tokeniser = AutoTokenizer.from_pretrained("jhu-clsp/ettin-encoder-68m")
encoder = AutoModel.from_pretrained("jhu-clsp/ettin-encoder-68m").eval()


def encode(rows):
    return encode_batch(tokeniser, rows)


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


def test_classifier_returns_one_score_per_class_for_each_row():
    input_ids, attention_mask, _ = encode_batch(tokeniser, rows)
    with torch.no_grad():
        logits = Classifier(encoder, 512, 2)(input_ids, attention_mask)
    assert logits.shape == (3, 2)


def test_classifier_scores_a_sentence_the_same_alone_or_padded_in_a_batch():
    torch.manual_seed(0)
    classifier = Classifier(encoder, 512, 2)
    batch_ids, batch_mask, _ = encode_batch(tokeniser, rows)
    alone_ids, alone_mask, _ = encode_batch(tokeniser, rows[1:2])
    assert alone_ids.shape[1] < batch_ids.shape[1]
    with torch.no_grad():
        batched = classifier(batch_ids, batch_mask)[1]
        alone = classifier(alone_ids, alone_mask)[0]
    assert torch.allclose(batched, alone, atol=1e-4)


def test_classifier_loss_reaches_the_head_and_the_encoder():
    classifier = Classifier(encoder, 512, 2)
    input_ids, attention_mask, labels = encode_batch(tokeniser, rows)
    torch.nn.functional.cross_entropy(classifier(input_ids, attention_mask), labels).backward()
    assert classifier.head.weight.grad.abs().sum() > 0
    assert next(encoder.parameters()).grad.abs().sum() > 0


class AlwaysPositive(torch.nn.Module):
    def forward(self, input_ids, attention_mask):
        return torch.tensor([[0.0, 1.0]]).repeat(input_ids.shape[0], 1)


def test_accuracy_of_a_model_that_always_answers_positive_is_the_share_of_positive_rows():
    assert accuracy(AlwaysPositive(), encode, rows, 2, "cpu") == 2 / 3


def test_train_step_repeated_on_the_same_rows_lowers_the_loss_and_moves_head_and_encoder():
    torch.manual_seed(0)
    classifier = Classifier(copy.deepcopy(encoder), 512, 2)
    head_before = classifier.head.weight.clone()
    encoder_before = next(classifier.encoder.parameters()).clone()
    optimiser = torch.optim.AdamW(classifier.parameters(), lr=1e-4)
    losses = [train_step(classifier, encode, rows, optimiser, "cpu") for _ in range(8)]
    assert isinstance(losses[0], float)
    assert losses[-1] < losses[0] / 2
    assert not torch.equal(classifier.head.weight, head_before)
    assert not torch.equal(next(classifier.encoder.parameters()), encoder_before)
    assert classifier.training


def test_train_pass_trains_on_every_row_once_in_an_order_set_by_the_seed(monkeypatch):
    numbered = [{"sentence": str(i), "label": 0} for i in range(7)]
    batches = []

    def record(model, encode, batch, optimiser, device, loss_function=None):
        batches.append([row["sentence"] for row in batch])
        return float(len(batches))

    monkeypatch.setattr("projects.encoder.benchmark.train_step", record)
    mean = train_pass(None, None, numbered, None, 3, "cpu", 0)
    first = [name for batch in batches for name in batch]
    assert [len(batch) for batch in batches] == [3, 3, 1]
    assert sorted(first) == [str(i) for i in range(7)]
    assert first != [str(i) for i in range(7)]
    assert mean == 2.0
    assert [row["sentence"] for row in numbered] == [str(i) for i in range(7)]
    batches.clear()
    train_pass(None, None, numbered, None, 3, "cpu", 0)
    assert [name for batch in batches for name in batch] == first
    batches.clear()
    train_pass(None, None, numbered, None, 3, "cpu", 1)
    assert [name for batch in batches for name in batch] != first


def test_learning_rate_multiplier_rises_in_a_line_through_warm_up_then_falls_in_a_line_to_zero():
    assert learning_rate_multiplier(0, 6315, 378) == 0.0
    assert learning_rate_multiplier(189, 6315, 378) == 0.5
    assert learning_rate_multiplier(378, 6315, 378) == 1.0
    assert learning_rate_multiplier(3346, 6315, 378) == pytest.approx(0.5, abs=1e-3)
    assert learning_rate_multiplier(6315, 6315, 378) == 0.0


def test_train_pass_moves_the_learning_rate_once_per_batch(monkeypatch):
    numbered = [{"sentence": str(i), "label": 0} for i in range(7)]
    optimiser = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lr_lambda=lambda step: learning_rate_multiplier(step, 6, 2))
    rates = []

    def record(model, encode, batch, optimiser, device, loss_function=None):
        rates.append(optimiser.param_groups[0]["lr"])
        optimiser.step()
        return 0.0

    monkeypatch.setattr("projects.encoder.benchmark.train_step", record)
    train_pass(None, None, numbered, optimiser, 3, "cpu", 0, scheduler)
    train_pass(None, None, numbered, optimiser, 3, "cpu", 1, scheduler)
    assert rates == [0.0, 0.5, 1.0, 0.75, 0.5, 0.25]
    assert optimiser.param_groups[0]["lr"] == 0.0


@pytest.mark.parametrize("task_name", ["sst2", "qnli", "mnli"])
def test_task_settings_match_the_columns_split_and_classes_of_the_dataset(task_name):
    settings = TASKS[task_name]
    sets = datasets.load_dataset("nyu-mll/glue", task_name)
    rows = sets[settings["validation"]]
    assert all(column in rows.column_names for column in settings["columns"])
    assert rows.features["label"].num_classes == settings["class_count"]
    assert set(rows["label"]) == set(range(settings["class_count"]))


def test_encode_batch_joins_two_columns_into_one_sequence_with_a_separator_between_and_after():
    rows = [{"question": "what is it ?", "sentence": "it is a cat .", "label": 1}, {"question": "who ?", "sentence": "nobody .", "label": 0}]
    input_ids, attention_mask, labels = encode_batch(tokeniser, rows, ("question", "sentence"))
    alone = tokeniser("what is it ?")["input_ids"]
    first = input_ids[0].tolist()
    assert first[: len(alone)] == alone
    assert first.count(tokeniser.sep_token_id) == 2
    assert first[-1] == tokeniser.sep_token_id
    assert input_ids.shape == attention_mask.shape
    assert labels.tolist() == [1, 0]


def test_encode_batch_cuts_a_long_pair_to_256_tokens_and_keeps_the_short_text_whole():
    rows = [{"question": "what is it ?", "sentence": "cat " * 600, "label": 0}]
    input_ids, _, _ = encode_batch(tokeniser, rows, ("question", "sentence"))
    alone = tokeniser("what is it ?")["input_ids"]
    assert input_ids.shape == (1, 256)
    assert input_ids[0].tolist()[: len(alone)] == alone


def test_get_train_and_validation_reads_the_matched_validation_split_for_mnli():
    _, validation = get_train_and_validation("mnli")
    assert len(validation) == 9815


def test_train_step_and_accuracy_work_on_a_pair_task_with_three_classes():
    rows = [
        {"premise": "a man is eating .", "hypothesis": "a person eats .", "label": 0},
        {"premise": "a man is eating .", "hypothesis": "he is hungry .", "label": 1},
        {"premise": "a man is eating .", "hypothesis": "nobody eats .", "label": 2},
    ]
    torch.manual_seed(0)
    classifier = Classifier(copy.deepcopy(encoder), 512, 3)
    optimiser = torch.optim.AdamW(classifier.parameters(), lr=1e-4)
    pairs = lambda batch: encode_batch(tokeniser, batch, ("premise", "hypothesis"))
    losses = [train_step(classifier, pairs, rows, optimiser, "cpu") for _ in range(25)]
    assert losses[-1] < losses[0]
    assert accuracy(classifier, pairs, rows, 2, "cpu") == 1.0


def test_working_score_is_the_mean_of_the_last_pass_accuracy_of_every_task(monkeypatch):
    calls = []

    def fake(model_name, task_name, passes, batch_size, learning_rate, seed, device):
        calls.append((model_name, task_name, passes, batch_size, learning_rate, seed, device))
        return {"sst2": [0.5, 0.9], "qnli": [0.9, 0.6], "mnli": [0.1, 0.3]}[task_name]

    monkeypatch.setattr("projects.encoder.benchmark.fine_tune", fake)
    scores = working_score("some-model", passes=2, seed=7, device="cpu")
    assert scores == {"sst2": 0.9, "qnli": 0.6, "mnli": 0.3, "mean": pytest.approx(0.6)}
    assert calls == [("some-model", task, 2, 32, 3e-5, 7, "cpu") for task in ("sst2", "qnli", "mnli")]
