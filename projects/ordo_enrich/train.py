import argparse
import copy
import dataclasses
import json
import random
import time
from pathlib import Path

import torch

from model import ModelConfig
from optimiser import AdamW, clip_gradients
from projects.ordo_enrich.compose import read
from projects.ordo_enrich.data import CLASSES, batch, encode_example, hide_tokens
from projects.ordo_enrich.loss import WEIGHTS, total_loss
from projects.ordo_enrich.model import Enricher
from projects.ordo_enrich.predict import evaluate, on_device
from tokeniser import BytePairTokeniser
from train import get_learning_rate, make_directory

CLASS_SIZES = {name: len(values) for name, values in CLASSES.items()}


def save_checkpoint(state, config, tokeniser, step, directory):
    torch.save({"state": state, "config": dataclasses.asdict(config), "class_sizes": CLASS_SIZES, "merges": tokeniser.merges, "tokens": tokeniser.tokens, "step": step}, directory / "checkpoint.pt")


def load_encoder(model, state):
    result = model.load_state_dict(state, strict=False)
    assert not result.unexpected_keys, f"weights the model has no place for: {result.unexpected_keys}"
    assert all(name.startswith(("tag_head.", "class_heads.")) for name in result.missing_keys), f"encoder weights missing: {result.missing_keys}"


def train(data_dir, output_dir, merges=2000, max_steps=3000, batch_size=64, learning_rate=1e-3, warm_up_steps=100, eval_interval=250, layers=4, heads=4, width=128, block_size=128, dropout=0.1, device="cpu", seed=0, hide=0.0, select="val", start_from=None, held_out=("free-dev", "written-dev", "written-dev-2", "written-dev-3", "hard")):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows = read(data_dir / "train.jsonl")
    val = read(data_dir / "val.jsonl")
    chooser = val if select == "val" else read(data_dir / f"{select}.jsonl")
    start = torch.load(start_from, weights_only=False) if start_from else None
    block_size = start["config"]["block_size"] if start else block_size
    tokeniser = BytePairTokeniser.from_parts(start["merges"], start["tokens"]) if start else BytePairTokeniser([" ".join(row["words"]) for row in rows], merges)
    examples = [encode_example(row, tokeniser) for row in rows]
    longest = max(len(example["ids"]) for example in examples)
    assert longest <= block_size, f"a training sentence has {longest} tokens, more than block size {block_size}"

    config = ModelConfig(vocab_size=tokeniser.vocab_size, block_size=block_size, n_layer=layers, n_head=heads, n_embedding_dimension=width, dropout=dropout)
    if start:
        config = ModelConfig(**{**start["config"], "dropout": dropout})
    model = Enricher(config, CLASS_SIZES)
    if start:
        load_encoder(model, start["state"])
    model = model.to(device)
    parameters = list(model.parameters())
    optimiser = AdamW(parameters)
    directory = make_directory(output_dir)
    print(f"{len(rows)} training sentences, {tokeniser.vocab_size} tokens, longest sentence {longest} tokens, {sum(p.numel() for p in parameters)} weights", flush=True)

    history = []
    best = {"sentences": -1.0}
    order = []
    started = time.time()
    for step in range(max_steps + 1):
        if step % eval_interval == 0 or step == max_steps:
            scores = evaluate(model, tokeniser, val)
            chosen = scores if select == "val" else evaluate(model, tokeniser, chooser)
            history.append({"step": step, "seconds": time.time() - started, **scores, "chooser_sentences": chosen["sentences"]})
            print(f"step {step}: held-out tag loss {scores['tag_loss']:.4f} nats per token, sentences with every word right {scores['sentences']:.1%}, on {select} {chosen['sentences']:.1%} ({time.time() - started:.0f} s)", flush=True)
            if chosen["sentences"] > best["sentences"]:
                best = {"sentences": chosen["sentences"], "step": step, "state": copy.deepcopy(model.state_dict())}
                save_checkpoint(best["state"], config, tokeniser, step, directory)
        if step == max_steps:
            break
        if len(order) < batch_size:
            order = rng.sample(range(len(examples)), len(examples))
        made = on_device(batch([examples[order.pop()] for _ in range(batch_size)]), device)
        loss, _ = total_loss(*model(hide_tokens(made["ids"], made["keep"], hide), made["keep"]), made["tags"], made["classes"], WEIGHTS)
        loss.backward()
        clip_gradients(parameters, 1.0)
        optimiser.learning_rate = get_learning_rate(step, warm_up_steps=warm_up_steps, max_steps=max_steps, max_learning_rate=learning_rate, min_learning_rate=learning_rate / 10)
        optimiser.step()
        optimiser.zero_grad()

    model.load_state_dict(best["state"])
    final = {"best_step": best["step"], "val": evaluate(model, tokeniser, val)}
    for name in held_out:
        if (data_dir / f"{name}.jsonl").exists():
            final[name] = evaluate(model, tokeniser, read(data_dir / f"{name}.jsonl"))
    (directory / "history.json").write_text(json.dumps({"steps": history, "final": final}, indent=1))
    for name, scores in final.items():
        if name != "best_step":
            print(f"{name}: sentences with every word right {scores['sentences']:.1%}, with the date words right {scores['dates']:.1%}, words right {scores['words']:.1%}, tag loss {scores['tag_loss']:.4f} nats per token", flush=True)
    print(f"run {directory}, best step {best['step']}, {time.time() - started:.0f} s")
    return model, tokeniser, directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="train the todo enricher: one tag per token and one class per sentence")
    parser.add_argument("--data-dir", type=Path, required=True, help="directory holding train.jsonl, val.jsonl and the held-out sets")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--merges", type=int, default=2000)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--warm-up-steps", type=int, default=100)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hide", type=float, default=0.0, help="share of tokens replaced by the unknown token in each training batch")
    parser.add_argument("--start-from", type=Path, help="checkpoint of a pretrained encoder; its tokeniser and model size replace --merges, --layers, --heads, --width and --block-size")
    parser.add_argument("--select", type=str, default="val", help="held-out set whose share of fully right sentences picks the saved checkpoint")
    args = parser.parse_args()
    train(**vars(args))
