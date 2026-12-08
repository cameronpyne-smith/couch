import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

from model import ModelConfig
from projects.ordo_enrich.compose import read
from projects.ordo_enrich.data import CLASSES, TAGS
from projects.ordo_enrich.model import Enricher
from tokeniser import BytePairTokeniser


def load(checkpoint):
    saved = torch.load(checkpoint, weights_only=False)
    model = Enricher(ModelConfig(**saved["config"]), saved["class_sizes"])
    model.load_state_dict(saved["state"])
    return model.eval(), BytePairTokeniser.from_parts(saved["merges"], saved["tokens"]), saved["config"]


def scores(model, tokeniser, task):
    ids = torch.tensor([tokeniser.encode(task)])
    with torch.no_grad():
        tag_logits, class_logits = model(ids, torch.ones_like(ids, dtype=torch.bool))
    return {"task": task, "ids": ids[0].tolist(), "tags": tag_logits[0].tolist(), "classes": {name: logits[0].tolist() for name, logits in class_logits.items()}}


def export(checkpoint, output_dir, examples=None, count=200):
    model, tokeniser, config = load(checkpoint)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_file({name: value.contiguous() for name, value in model.state_dict().items()}, str(output_dir / "model.safetensors"))
    described = {
        "layers": config["n_layer"],
        "heads": config["n_head"],
        "width": config["n_embedding_dimension"],
        "block_size": config["block_size"],
        "pad": BytePairTokeniser.PAD,
        "unknown": BytePairTokeniser.UNKNOWN,
        "tags": TAGS,
        "classes": CLASSES,
        "tokens": tokeniser.tokens,
        "merges": [list(pair) for pair in tokeniser.merges],
    }
    (output_dir / "config.json").write_text(json.dumps(described, ensure_ascii=False))
    if examples:
        tasks = [row["task"] for row in read(examples)][:count]
        (output_dir / "parity.jsonl").write_text("".join(json.dumps(scores(model, tokeniser, task), ensure_ascii=False) + "\n" for task in tasks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="write a trained enricher as files another program can load: weights, the tokeniser and model shape, and the scores it gives example sentences so that program can check itself")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--examples", type=Path, help="sentences whose scores are written for checking another implementation")
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    export(**vars(args))
