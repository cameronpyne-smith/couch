import json
import math
import subprocess
import sys
import time
from pathlib import Path

import datasets
import torch
from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer

from projects.encoder.benchmark import Classifier, encode_batch, learning_rate_multiplier, train_pass
from projects.encoder.ours import is_ours, load_encoder, load_tokeniser

PAIR = ("sentence1", "sentence2")
GLUE_TASKS = {
    "mnli": {"columns": ("premise", "hypothesis"), "validation": "validation_matched", "class_count": 3, "headline": "accuracy", "small": False},
    "qqp": {"columns": ("question1", "question2"), "validation": "validation", "class_count": 2, "headline": "accuracy", "small": False},
    "qnli": {"columns": ("question", "sentence"), "validation": "validation", "class_count": 2, "headline": "accuracy", "small": False},
    "sst2": {"columns": ("sentence",), "validation": "validation", "class_count": 2, "headline": "accuracy", "small": False},
    "cola": {"columns": ("sentence",), "validation": "validation", "class_count": 2, "headline": "matthews", "small": True},
    "mrpc": {"columns": PAIR, "validation": "validation", "class_count": 2, "headline": "f1", "small": True},
    "stsb": {"columns": PAIR, "validation": "validation", "class_count": 1, "headline": "spearman", "small": True},
    "rte": {"columns": PAIR, "validation": "validation", "class_count": 2, "headline": "accuracy", "small": True},
}
FROM_MNLI = ("rte", "mrpc", "stsb")
BIG_LEARNING_RATES = (5e-5, 8e-5)
SMALL_LEARNING_RATES = (1e-5, 3e-5, 5e-5, 8e-5)
SMALL_SEEDS = (0, 1, 2)


def accuracy_of(predictions, labels):
    return sum(p == l for p, l in zip(predictions, labels)) / len(labels)


def f1_of(predictions, labels):
    true_positive = sum(p == 1 and l == 1 for p, l in zip(predictions, labels))
    flagged, positive = sum(p == 1 for p in predictions), sum(l == 1 for l in labels)
    if true_positive == 0:
        return 0.0
    precision, recall = true_positive / flagged, true_positive / positive
    return 2 * precision * recall / (precision + recall)


def matthews_of(predictions, labels):
    tp = sum(p == 1 and l == 1 for p, l in zip(predictions, labels))
    tn = sum(p == 0 and l == 0 for p, l in zip(predictions, labels))
    fp = sum(p == 1 and l == 0 for p, l in zip(predictions, labels))
    fn = sum(p == 0 and l == 1 for p, l in zip(predictions, labels))
    bottom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / bottom if bottom else 0.0


def pearson_of(xs, ys):
    mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
    top = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    bottom = math.sqrt(sum((x - mean_x) ** 2 for x in xs) * sum((y - mean_y) ** 2 for y in ys))
    return top / bottom if bottom else 0.0


def ranks_of(values):
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks, start = [0.0] * len(values), 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        for position in range(start, end + 1):
            ranks[order[position]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def spearman_of(xs, ys):
    return pearson_of(ranks_of(xs), ranks_of(ys))


def scores_of(task_name, predictions, labels):
    if GLUE_TASKS[task_name]["class_count"] == 1:
        return {"pearson": pearson_of(predictions, labels), "spearman": spearman_of(predictions, labels)}
    return {"accuracy": accuracy_of(predictions, labels), "f1": f1_of(predictions, labels), "matthews": matthews_of(predictions, labels)}


def squared_error(outputs, labels):
    return torch.nn.functional.mse_loss(outputs.squeeze(-1).float(), labels.float())


def predict(model, encode, rows, batch_size, device, regression):
    model.eval()
    predictions = []
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        for chunk in range(0, len(rows), batch_size):
            input_ids, attention_mask, _ = encode(rows[chunk : chunk + batch_size])
            outputs = model(input_ids.to(device), attention_mask.to(device))
            predictions.extend(outputs.squeeze(-1).float().tolist() if regression else outputs.argmax(dim=-1).tolist())
    return predictions


def load_task(task_name, limit=None):
    sets = datasets.load_dataset("nyu-mll/glue", task_name)
    train, validation = sets["train"].to_list(), sets[GLUE_TASKS[task_name]["validation"]].to_list()
    mismatched = sets["validation_mismatched"].to_list() if task_name == "mnli" else None
    if limit:
        return train[:limit], validation[:limit], mismatched and mismatched[:limit]
    return train, validation, mismatched


class PooledClassifier(torch.nn.Module):
    def __init__(self, encoder, dense, norm, width, class_count):
        super().__init__()
        self.encoder = encoder
        self.dense = dense
        self.norm = norm
        self.head = torch.nn.Linear(width, class_count)

    def forward(self, input_ids, attention_mask):
        vectors = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        keep = attention_mask.unsqueeze(-1)
        mean = (vectors * keep).sum(dim=1) / keep.sum(dim=1)
        return self.head(self.norm(torch.nn.functional.gelu(self.dense(mean))))


def tokeniser_for(model_name):
    return load_tokeniser(model_name) if is_ours(model_name) else AutoTokenizer.from_pretrained(model_name)


def build_model(model_name, class_count, head, weights=None):
    if is_ours(model_name):
        assert head == "first"
        encoder = load_encoder(model_name)
        if weights:
            encoder.load_state_dict(torch.load(weights))
        return Classifier(encoder, encoder.config.hidden_size, class_count)
    if head == "pooled":
        pretrained = AutoModelForMaskedLM.from_pretrained(model_name)
        model = PooledClassifier(pretrained.model, pretrained.head.dense, pretrained.head.norm, pretrained.config.hidden_size, class_count)
        if weights:
            model.load_state_dict(torch.load(weights), strict=False)
        return model
    encoder = AutoModel.from_pretrained(model_name)
    if weights:
        encoder.load_state_dict(torch.load(weights))
    return Classifier(encoder, encoder.config.hidden_size, class_count)


def weights_to_carry(model, head):
    if head == "pooled":
        return {name: value for name, value in model.state_dict().items() if not name.startswith("head.")}
    return model.encoder.state_dict()


def fine_tune_glue(model_name, task_name, passes, batch_size, learning_rate, seed, device="cuda", encoder_weights=None, save_encoder=None, limit=None, head="first"):
    torch.manual_seed(seed)
    settings = GLUE_TASKS[task_name]
    regression = settings["class_count"] == 1
    tokeniser = tokeniser_for(model_name)
    encode = lambda rows: encode_batch(tokeniser, rows, settings["columns"])
    model = build_model(model_name, settings["class_count"], head, encoder_weights).to(device)
    train, validation, mismatched = load_task(task_name, limit)
    labels = [row["label"] for row in validation]
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = passes * math.ceil(len(train) / batch_size)
    warm_up_steps = max(1, int(0.06 * total_steps))
    scheduler = LambdaLR(optimiser, lr_lambda=lambda step: learning_rate_multiplier(step, total_steps, warm_up_steps))
    loss_function = squared_error if regression else torch.nn.functional.cross_entropy
    results = []
    for pass_number in range(passes):
        loss = train_pass(model, encode, train, optimiser, batch_size, device, seed + pass_number, scheduler, loss_function)
        scores = scores_of(task_name, predict(model, encode, validation, batch_size, device, regression), labels)
        if mismatched:
            other = predict(model, encode, mismatched, batch_size, device, regression)
            scores["accuracy_mismatched"] = accuracy_of(other, [row["label"] for row in mismatched])
        results.append({"loss": loss, **scores})
        print(f"{task_name} lr {learning_rate} seed {seed} pass {pass_number + 1}: loss {loss:.3f}, {settings['headline']} {scores[settings['headline']]:.3f}", flush=True)
    if save_encoder:
        torch.save(weights_to_carry(model, head), save_encoder)
    return results


def planned_runs(big_learning_rates=BIG_LEARNING_RATES, small_learning_rates=SMALL_LEARNING_RATES, seeds=SMALL_SEEDS):
    runs = []
    for task_name, settings in GLUE_TASKS.items():
        if not settings["small"]:
            rates = big_learning_rates + ((3e-5,) if task_name == "qqp" else ())
            runs += [{"task": task_name, "learning_rate": rate, "seed": 0, "start": "pretrained", "passes": 3} for rate in sorted(rates)]
    for start in ("pretrained", "mnli"):
        for task_name, settings in GLUE_TASKS.items():
            if settings["small"] and (start == "pretrained" or task_name in FROM_MNLI):
                runs += [{"task": task_name, "learning_rate": rate, "seed": seed, "start": start, "passes": 10} for rate in small_learning_rates for seed in seeds]
    return runs


def head_experiment_runs(small_learning_rates=SMALL_LEARNING_RATES, seeds=SMALL_SEEDS):
    runs = [{"task": "mnli", "learning_rate": 5e-5, "seed": 0, "start": "pretrained", "passes": 3}]
    runs += [{"task": "sst2", "learning_rate": rate, "seed": 0, "start": "pretrained", "passes": 3} for rate in BIG_LEARNING_RATES]
    for task_name, start in (("cola", "pretrained"), ("stsb", "mnli"), ("rte", "mnli")):
        runs += [{"task": task_name, "learning_rate": rate, "seed": seed, "start": start, "passes": 10} for rate in small_learning_rates for seed in seeds]
    return runs


def best_mnli_rate(done):
    finished = [row for row in done if row["task"] == "mnli"]
    return max(finished, key=lambda row: row["results"][-1]["accuracy"])["learning_rate"]


def wait_for_free_card():
    while len(subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout.strip().splitlines()) > 1:
        print("waiting: ollama has a model loaded", flush=True)
        time.sleep(60)


def full_score(model_name, out, device="cuda", runs=None, head="first"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    log = out / "runs.jsonl"
    done = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    key = lambda row: (row["task"], row["learning_rate"], row["seed"], row["start"])
    finished = {key(row) for row in done}
    for run in runs or planned_runs():
        if key(run) in finished:
            continue
        wait_for_free_card()
        started = time.time()
        weights = out / f"mnli-{best_mnli_rate(done)}.pt" if run["start"] == "mnli" else None
        save = out / f"mnli-{run['learning_rate']}.pt" if run["task"] == "mnli" else None
        results = fine_tune_glue(model_name, run["task"], run["passes"], 32, run["learning_rate"], run["seed"], device, weights, save, head=head)
        row = {**run, "model": model_name, "results": results, "seconds": round(time.time() - started)}
        done.append(row)
        with open(log, "a") as file:
            file.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    if sys.argv[3:] == ["pooled"]:
        full_score(sys.argv[1], sys.argv[2], runs=head_experiment_runs(), head="pooled")
    else:
        full_score(sys.argv[1], sys.argv[2])
