import datasets
import math
import torch
import torch.nn as nn
import random
import sys

from torch.optim.lr_scheduler import LambdaLR
from transformers import AutoModel, AutoTokenizer

TASKS = {
    "sst2": {"columns": ("sentence",), "validation": "validation", "class_count": 2},
    "qnli": {"columns": ("question", "sentence"), "validation": "validation", "class_count": 2},
    "mnli": {"columns": ("premise", "hypothesis"), "validation": "validation_matched", "class_count": 3},
}

def get_train_and_validation(task_name: str = "sst2"):
    sets = datasets.load_dataset("nyu-mll/glue", task_name)
    return sets["train"], sets[TASKS[task_name]["validation"]]

def encode_batch(tokeniser, rows: list[dict[str, object]], columns=("sentence",)):
    texts = [[row[column] for row in rows] for column in columns]
    labels = torch.tensor([row["label"] for row in rows])
    out = tokeniser(*texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    return out["input_ids"], out["attention_mask"], labels

class Classifier(nn.Module):
    def __init__(self, encoder, width: int, class_count: int):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(width, class_count)

    def forward(self, input_ids, attention_mask):
        vectors = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(vectors[:, 0])

def accuracy(model: Classifier, encode, rows, batch_size, device):
    model.eval()
    total = 0
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        for chunk in range(0, len(rows), batch_size):
            input_ids, attention_mask, labels = encode(rows[chunk : chunk + batch_size])
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
            logits = model(input_ids, attention_mask)
            predictions = logits.argmax(dim=-1)
            total += (predictions == labels).sum().item()
    return total / len(rows)

def train_step(model, encode, rows, optimiser, device="cuda", loss_function=torch.nn.functional.cross_entropy):
    model.train()
    input_ids, attention_mask, labels = encode(rows)
    input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        logits = model(input_ids, attention_mask)
        loss = loss_function(logits, labels)
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    return loss.item()

def train_pass(model, encode, rows, optimiser, batch_size, device, seed, scheduler=None, loss_function=torch.nn.functional.cross_entropy):
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    losses = []
    for chunk in range(0, len(order), batch_size):
        batch = [rows[i] for i in order[chunk : chunk + batch_size]]
        loss = train_step(model, encode, batch, optimiser, device, loss_function)
        if scheduler is not None:
            scheduler.step()
        losses.append(loss)
    mean = sum(losses) / len(losses)
    return mean

def fine_tune(model_name, task_name, passes, batch_size, learning_rate, seed, device="cuda"):
    torch.manual_seed(seed)
    settings = TASKS[task_name]
    tokeniser = AutoTokenizer.from_pretrained(model_name)
    encode = lambda rows: encode_batch(tokeniser, rows, settings["columns"])
    encoder = AutoModel.from_pretrained(model_name)
    model = Classifier(encoder, encoder.config.hidden_size, settings["class_count"]).to(device)
    train, validation = get_train_and_validation(task_name)
    train = train.to_list()
    validation = validation.to_list()
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = passes * math.ceil(len(train) / batch_size)
    warm_up_steps = int(0.06 * total_steps)
    scheduler = LambdaLR(optimiser, lr_lambda=lambda step: learning_rate_multiplier(step, total_steps, warm_up_steps))
    accuracies = []
    for pass_number in range(passes):
        loss = train_pass(model, encode, train, optimiser, batch_size, device, seed + pass_number, scheduler)
        score = accuracy(model, encode, validation, batch_size, device)
        print(f"pass {pass_number + 1}: loss {loss:.3f} nats, accuracy {score:.3f}")
        accuracies.append(score)
    return accuracies

def learning_rate_multiplier(step, total_steps, warm_up_steps) -> float:
    if step < warm_up_steps:
        return step / warm_up_steps
    return (total_steps - step) / (total_steps - warm_up_steps)

def working_score(model_name, passes=3, batch_size=32, learning_rate=3e-5, seed=0, device="cuda"):
    scores = {}
    for task_name in TASKS:
        scores[task_name] = fine_tune(model_name, task_name, passes, batch_size, learning_rate, seed, device)[-1]
        print(f"{task_name}: {scores[task_name]:.3f}")
    scores["mean"] = sum(scores[task_name] for task_name in TASKS) / len(TASKS)
    return scores

if __name__ == "__main__":
    print(working_score(sys.argv[1] if len(sys.argv) > 1 else "jhu-clsp/ettin-encoder-68m"))
