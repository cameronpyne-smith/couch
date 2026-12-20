import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer

from finetune import sft
from finetune.first_token import auc
from finetune.lora import load_lora_adapter
from projects.reviewdo.rows import MODEL, answer

CLEAN = answer([])


def summary(scored):
    bug = [log_p for label, log_p in scored if label == "bug"]
    clean = [log_p for label, log_p in scored if label == "clean"]
    half = math.log(0.5)
    share = lambda values: sum(v < half for v in values) / len(values) if values else float("nan")
    return {"bug rows": len(bug), "clean rows": len(clean), "bug flagged": share(bug), "clean flagged": share(clean), "ranking": auc([-v for v in bug], [-v for v in clean])}


def clean_log_prob(model, tokeniser, example):
    pair = sft.encode({**example, "answer": CLEAN}, tokeniser)
    batch = sft.to_device([pair], tokeniser.pad_token_id, "cuda")
    with torch.no_grad():
        return -sft.compute_loss(model, *batch).item()


def generate(model, tokeniser, example, max_new_tokens):
    ids, labels = sft.encode(example, tokeniser)
    prompt = torch.tensor([[i for i, l in zip(ids, labels) if l == sft.IGNORE]], device="cuda")
    with torch.no_grad():
        out = model.generate(prompt, max_new_tokens=max_new_tokens, do_sample=False)
    return tokeniser.decode(out[0, prompt.shape[1] :], skip_special_tokens=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--layers", type=int, nargs=2)
    parser.add_argument("--generate", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=700)
    args = parser.parse_args()
    examples = sft.load_examples(args.data)
    tokeniser = AutoTokenizer.from_pretrained(MODEL)
    if args.adapter:
        model, _ = sft.load_model(args.rank, args.alpha, "cuda", MODEL, 4, range(*args.layers) if args.layers else None)
        load_lora_adapter(model, args.adapter / "adapter.pt")
    else:
        model = sft.load_base(MODEL, 4)
    model.eval()
    scored = []
    with args.out.open("w") as file:
        for number, example in enumerate(examples):
            log_p = clean_log_prob(model, tokeniser, example)
            scored.append((example["label"], log_p))
            record = {"row": number, "label": example["label"], "clean": example.get("clean"), "tokens": example.get("tokens"), "log_p_clean": log_p}
            if number < args.generate:
                record["answer"] = generate(model, tokeniser, example, args.max_new_tokens)
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            file.flush()
    print(json.dumps(summary(scored)))
