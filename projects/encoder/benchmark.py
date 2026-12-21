import datasets
import torch

def get_train_and_validation(task_name: str = "sst2"):
    sets = datasets.load_dataset("nyu-mll/glue", task_name)
    return sets["train"], sets["validation"]

def encode_batch(tokeniser, rows: list[dict[str, object]]):
    sentences = [row["sentence"] for row in rows]
    labels = torch.tensor([row["label"] for row in rows])
    out = tokeniser(sentences, padding=True, truncation=True, return_tensors="pt")
    return out["input_ids"], out["attention_mask"], labels

