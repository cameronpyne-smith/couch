import datasets
import pytest
import torch
from scipy.stats import pearsonr, spearmanr
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from projects.encoder.benchmark import Classifier, encode_batch, train_step
from projects.encoder.glue import FROM_MNLI, GLUE_TASKS, accuracy_of, best_mnli_rate, build_model, f1_of, head_experiment_runs, matthews_of, pearson_of, planned_runs, predict, scores_of, spearman_of, squared_error, weights_to_carry

MODEL = "jhu-clsp/ettin-encoder-17m"


def test_f1_balances_how_many_flags_were_right_with_how_many_positives_were_found():
    predictions, labels = [1, 1, 1, 0, 0, 0], [1, 1, 0, 1, 0, 0]
    assert accuracy_of(predictions, labels) == pytest.approx(4 / 6)
    assert f1_of(predictions, labels) == pytest.approx(2 / 3)
    assert f1_of([0, 0], [1, 0]) == 0.0


def test_matthews_is_one_for_perfect_zero_for_always_the_common_class_and_minus_one_for_inverted():
    labels = [1, 1, 1, 1, 0]
    assert matthews_of(labels, labels) == pytest.approx(1.0)
    assert matthews_of([1, 1, 1, 1, 1], labels) == 0.0
    assert accuracy_of([1, 1, 1, 1, 1], labels) == 0.8
    assert matthews_of([0, 0, 0, 0, 1], labels) == pytest.approx(-1.0)


def test_pearson_and_spearman_match_scipy_including_tied_values():
    xs, ys = [0.1, 2.5, 2.5, 4.0, 3.3, 1.0, 2.5], [0.0, 3.0, 2.0, 5.0, 2.0, 1.5, 2.0]
    assert pearson_of(xs, ys) == pytest.approx(pearsonr(xs, ys)[0])
    assert spearman_of(xs, ys) == pytest.approx(spearmanr(xs, ys)[0])


def test_scores_are_correlations_for_the_regression_task_and_class_scores_for_the_rest():
    assert set(scores_of("stsb", [1.0, 2.0, 3.5], [1.0, 2.5, 3.0])) == {"pearson", "spearman"}
    assert set(scores_of("cola", [1, 0], [1, 1])) == {"accuracy", "f1", "matthews"}


@pytest.mark.parametrize("task_name", list(GLUE_TASKS))
def test_glue_task_settings_match_the_columns_split_and_label_kind_of_the_dataset(task_name):
    settings = GLUE_TASKS[task_name]
    validation = datasets.load_dataset("nyu-mll/glue", task_name)[settings["validation"]]
    assert set(settings["columns"]) <= set(validation.column_names)
    labels = set(validation["label"])
    if settings["class_count"] == 1:
        assert all(isinstance(label, float) and 0 <= label <= 5 for label in labels)
    else:
        assert labels == set(range(settings["class_count"]))


def test_a_one_output_model_learns_similarity_numbers_by_squared_error_and_predict_returns_them():
    torch.manual_seed(0)
    tokeniser = AutoTokenizer.from_pretrained(MODEL)
    encoder = AutoModel.from_pretrained(MODEL)
    model = Classifier(encoder, encoder.config.hidden_size, 1)
    rows = [
        {"sentence1": "A man is playing a guitar.", "sentence2": "A man plays the guitar.", "label": 4.8},
        {"sentence1": "A dog runs in a field.", "sentence2": "The stock market fell.", "label": 0.2},
        {"sentence1": "Two children are eating.", "sentence2": "Kids are having lunch.", "label": 3.5},
    ]
    encode = lambda batch: encode_batch(tokeniser, batch, ("sentence1", "sentence2"))
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4)
    losses = [train_step(model, encode, rows, optimiser, "cpu", squared_error) for _ in range(30)]
    assert losses[-1] < 0.1 * losses[0]
    predictions = predict(model, encode, rows, 2, "cpu", regression=True)
    assert len(predictions) == 3 and all(isinstance(value, float) for value in predictions)
    assert spearman_of(predictions, [row["label"] for row in rows]) == pytest.approx(1.0)


def test_the_plan_runs_big_tasks_once_per_rate_and_small_tasks_per_rate_and_seed_with_three_also_from_mnli():
    runs = planned_runs()
    count = lambda task, start: sum(run["task"] == task and run["start"] == start for run in runs)
    assert [count(task, "pretrained") for task in ("mnli", "qqp", "qnli", "sst2")] == [2, 3, 2, 2]
    assert all(count(task, "pretrained") == 12 for task in ("cola", "mrpc", "stsb", "rte"))
    assert {task: count(task, "mnli") for task in GLUE_TASKS if count(task, "mnli")} == {task: 12 for task in FROM_MNLI}
    assert [run["task"] for run in runs[:2]] == ["mnli"] * 2
    assert len({(run["task"], run["learning_rate"], run["seed"], run["start"]) for run in runs}) == len(runs)


def test_the_mnli_start_uses_the_rate_with_the_best_last_pass_accuracy():
    done = [
        {"task": "mnli", "learning_rate": 2e-5, "results": [{"accuracy": 0.9}, {"accuracy": 0.84}]},
        {"task": "mnli", "learning_rate": 5e-5, "results": [{"accuracy": 0.8}, {"accuracy": 0.86}]},
        {"task": "qnli", "learning_rate": 8e-5, "results": [{"accuracy": 0.99}]},
    ]
    assert best_mnli_rate(done) == 5e-5


def test_the_pooled_head_gives_the_same_outputs_as_the_library_classifier_with_the_same_last_layer():
    torch.manual_seed(0)
    tokeniser = AutoTokenizer.from_pretrained(MODEL)
    library = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3).eval()
    assert library.config.classifier_pooling == "mean"
    model = build_model(MODEL, 3, "pooled").eval()
    model.head.load_state_dict(library.classifier.state_dict())
    batch = tokeniser(["A short one.", "A much longer sentence, so the first is padded."], padding=True, return_tensors="pt")
    with torch.no_grad():
        ours = model(batch["input_ids"], batch["attention_mask"])
        theirs = library(**batch).logits
    assert torch.allclose(ours, theirs, atol=1e-5)


def test_the_pooled_head_ignores_padding():
    tokeniser = AutoTokenizer.from_pretrained(MODEL)
    model = build_model(MODEL, 2, "pooled").eval()
    alone = tokeniser(["A short one."], return_tensors="pt")
    padded = tokeniser(["A short one.", "A much longer sentence, so the first is padded."], padding=True, return_tensors="pt")
    with torch.no_grad():
        assert torch.allclose(model(alone["input_ids"], alone["attention_mask"])[0], model(padded["input_ids"], padded["attention_mask"])[0], atol=1e-4)


def test_carried_weights_leave_out_the_last_layer_and_load_into_a_model_with_a_different_class_count(tmp_path):
    torch.manual_seed(0)
    model = build_model(MODEL, 3, "pooled")
    with torch.no_grad():
        model.dense.weight.add_(1.0)
    carried = weights_to_carry(model, "pooled")
    assert not any(name.startswith("head.") for name in carried)
    torch.save(carried, tmp_path / "carried.pt")
    other = build_model(MODEL, 1, "pooled", tmp_path / "carried.pt")
    assert torch.equal(other.dense.weight, model.dense.weight)
    assert torch.equal(other.encoder.state_dict()["embeddings.tok_embeddings.weight"], model.encoder.state_dict()["embeddings.tok_embeddings.weight"])
    assert other.head.out_features == 1


def test_the_head_experiment_trains_mnli_first_and_starts_stsb_and_rte_from_it():
    runs = head_experiment_runs()
    assert runs[0]["task"] == "mnli"
    assert {(run["task"], run["start"]) for run in runs} == {("mnli", "pretrained"), ("sst2", "pretrained"), ("cola", "pretrained"), ("stsb", "mnli"), ("rte", "mnli")}
    assert len(runs) == 1 + 2 + 3 * 12
