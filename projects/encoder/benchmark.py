import datasets
import torch
import torch.nn as nn
import random

from transformers import AutoModel, AutoTokenizer

def get_train_and_validation(task_name: str = "sst2"):
    sets = datasets.load_dataset("nyu-mll/glue", task_name)
    return sets["train"], sets["validation"]

def encode_batch(tokeniser, rows: list[dict[str, object]]):
    sentences = [row["sentence"] for row in rows]
    labels = torch.tensor([row["label"] for row in rows])
    out = tokeniser(sentences, padding=True, truncation=True, return_tensors="pt")
    return out["input_ids"], out["attention_mask"], labels

class Classifier(nn.Module):
    def __init__(self, encoder, width: int, class_count: int):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(width, class_count)

    def forward(self, input_ids, attention_mask):
        vectors = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        return self.head(vectors[:, 0])

def accuracy(model: Classifier, tokeniser, rows, batch_size, device):
    model.eval()
    total = 0
    with torch.no_grad():
        for chunk in range(0, len(rows), batch_size):
            input_ids, attention_mask, labels = encode_batch(tokeniser, rows[chunk : chunk + batch_size])
            input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
            logits = model(input_ids, attention_mask)
            predictions = logits.argmax(dim=-1)
            total += (predictions == labels).sum().item()
    return total / len(rows)

def train_step(model, tokeniser, rows, optimiser, device="cuda"):
    model.train()
    input_ids, attention_mask, labels = encode_batch(tokeniser, rows)
    input_ids, attention_mask, labels = input_ids.to(device), attention_mask.to(device), labels.to(device)
    logits = model(input_ids, attention_mask)
    loss = torch.nn.functional.cross_entropy(logits, labels)
    optimiser.zero_grad()
    loss.backward()
    optimiser.step()
    return loss.item()

def train_pass(model, tokeniser, rows, optimiser, batch_size, device, seed):
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    losses = []
    for chunk in range(0, len(order), batch_size):
        batch = [rows[i] for i in order[chunk : chunk + batch_size]]
        loss = train_step(model, tokeniser, batch, optimiser, device)
        losses.append(loss)
    mean = sum(losses) / len(losses)
    return mean

def fine_tune(model_name, task_name, passes, batch_size, learning_rate, seed, device="cuda"):
    torch.manual_seed(seed)
    tokeniser = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name)
    model = Classifier(encoder, encoder.config.hidden_size, 2).to(device)
    train, validation = get_train_and_validation(task_name)
    train = train.to_list()
    validation = validation.to_list()
    optimiser = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    accuracies = []
    for pass_number in range(passes):
        loss = train_pass(model, tokeniser, train, optimiser, batch_size, device, seed + pass_number)
        score = accuracy(model, tokeniser, validation, batch_size, device)
        print(f"pass {pass_number + 1}: loss {loss:.3f} nats, accuracy {score:.3f}")
        accuracies.append(score)
    return accuracies

if __name__ == "__main__":
    fine_tune("jhu-clsp/ettin-encoder-68m", "sst2", 3, 32, 3e-5, 0, "cuda")
