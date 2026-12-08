import argparse
import dataclasses
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch

from model import ModelConfig
from optimiser import AdamW, clip_gradients
from projects.ordo_enrich.data import hidden_inputs
from projects.ordo_enrich.loss import IGNORE, masked_cross_entropy
from projects.ordo_enrich.model import Enricher
from projects.ordo_enrich.train import CLASS_SIZES
from tokeniser import BytePairTokeniser
from train import get_learning_rate, make_directory

HEADS = ("tag_head.", "class_heads.")


def read_sentences(path):
    return [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def weighted_word_counts(sources, shares, most_common):
    counts = Counter()
    for sentences, share in zip(sources, shares):
        words = Counter(word for sentence in sentences for word in sentence.split())
        total = sum(words.values())
        for word, count in words.items():
            counts[word] += share * count / total
    return Counter({tuple(" " + word): count for word, count in counts.most_common(most_common)})


def packed(sentences, tokeniser, block_size):
    encoded = [tokeniser.encode(sentence) for sentence in sentences]
    encoded = [ids for ids in encoded if 0 < len(ids) <= block_size]
    lengths = torch.tensor([len(ids) for ids in encoded])
    ends = lengths.cumsum(dim=0)
    return {"ids": torch.tensor([i for ids in encoded for i in ids]), "starts": ends - lengths, "ends": ends}


def held_back(source, count):
    return {"ids": source["ids"], "starts": source["starts"][-count:], "ends": source["ends"][-count:]}, {"ids": source["ids"], "starts": source["starts"][:-count], "ends": source["ends"][:-count]}


def sentences_of(source, rows):
    return [source["ids"][source["starts"][row] : source["ends"][row]] for row in rows]


def padded(sentences, device):
    ids = torch.nn.utils.rnn.pad_sequence(sentences, batch_first=True, padding_value=BytePairTokeniser.PAD).to(device)
    return ids, ids != BytePairTokeniser.PAD


def hidden_token_loss(model, inputs, keep, targets):
    hidden = targets != IGNORE
    vectors = model.encode(inputs, keep)
    return masked_cross_entropy(model.token_logits(vectors[hidden]), targets[hidden])


def evaluate(model, source, rate, vocab_size, device, batch_size=500):
    generator = torch.Generator().manual_seed(0)
    total, count = 0.0, 0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(source["starts"]), batch_size):
            ids, keep = padded(sentences_of(source, range(start, min(start + batch_size, len(source["starts"])))), "cpu")
            inputs, targets = hidden_inputs(ids, keep, rate, vocab_size, generator)
            hidden = (targets != IGNORE).sum().item()
            total += hidden_token_loss(model, inputs.to(device), keep.to(device), targets.to(device)).item() * hidden
            count += hidden
    model.train()
    return total / max(count, 1)


def encoder_state(model):
    return {name: value for name, value in model.state_dict().items() if not name.startswith(HEADS)}


def pretrain(text, shares, output_dir, merges=6000, most_common=30000, max_steps=40000, batch_size=256, learning_rate=5e-4, warm_up_steps=1000, eval_interval=2000, layers=6, heads=8, width=256, block_size=128, dropout=0.1, rate=0.15, held_out=1000, device="cpu", seed=0):
    assert len(text) == len(shares), "one share for each text file"
    torch.manual_seed(seed)
    rng = random.Random(seed)
    names = [Path(path).stem for path in text]
    sources = []
    for path in text:
        sentences = read_sentences(path)
        rng.shuffle(sentences)
        sources.append(sentences)
    started = time.time()
    tokeniser = BytePairTokeniser.from_word_counts(weighted_word_counts(sources, shares, most_common), merges)
    print(f"tokeniser {tokeniser.vocab_size} tokens ({time.time() - started:.0f} s)", flush=True)
    split = [held_back(packed(sentences, tokeniser, block_size), held_out) for sentences in sources]
    val = [part[0] for part in split]
    train = [part[1] for part in split]
    assert all(len(source["starts"]) > 0 for source in train), "a text file has no sentence left to train on"
    print(f"encoded {', '.join(f'{name} {len(source['starts'])}' for name, source in zip(names, train))} ({time.time() - started:.0f} s)", flush=True)

    config = ModelConfig(vocab_size=tokeniser.vocab_size, block_size=block_size, n_layer=layers, n_head=heads, n_embedding_dimension=width, dropout=dropout)
    model = Enricher(config, CLASS_SIZES).to(device)
    parameters = [parameter for name, parameter in model.named_parameters() if not name.startswith(HEADS)]
    optimiser = AdamW(parameters)
    directory = make_directory(output_dir)
    print(f"{sum(p.numel() for p in parameters)} weights", flush=True)

    history = []
    started = time.time()
    for step in range(max_steps + 1):
        if step % eval_interval == 0 or step == max_steps:
            losses = {name: evaluate(model, source, rate, tokeniser.vocab_size, device) for name, source in zip(names, val)}
            history.append({"step": step, "seconds": time.time() - started, **losses})
            print(f"step {step}: held-out loss in nats per hidden token {', '.join(f'{name} {loss:.3f}' for name, loss in losses.items())} ({time.time() - started:.0f} s)", flush=True)
            torch.save({"state": encoder_state(model), "config": dataclasses.asdict(config), "merges": tokeniser.merges, "tokens": tokeniser.tokens, "step": step}, directory / "checkpoint.pt")
            (directory / "history.json").write_text(json.dumps(history, indent=1))
        if step == max_steps:
            break
        picks = Counter(rng.choices(range(len(train)), weights=shares, k=batch_size))
        ids, keep = padded([sentence for index, count in picks.items() for sentence in sentences_of(train[index], [rng.randrange(len(train[index]["starts"])) for _ in range(count)])], device)
        inputs, targets = hidden_inputs(ids, keep, rate, tokeniser.vocab_size)
        loss = hidden_token_loss(model, inputs, keep, targets)
        loss.backward()
        clip_gradients(parameters, 1.0)
        optimiser.learning_rate = get_learning_rate(step, warm_up_steps=warm_up_steps, max_steps=max_steps, max_learning_rate=learning_rate, min_learning_rate=learning_rate / 10)
        optimiser.step()
        optimiser.zero_grad()
    print(f"run {directory}, {time.time() - started:.0f} s")
    return model, tokeniser, directory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="pretrain the todo enricher's encoder on unlabelled text: hide some tokens and predict them")
    parser.add_argument("--text", type=Path, nargs="+", required=True, help="text files, one sentence per line")
    parser.add_argument("--shares", type=float, nargs="+", required=True, help="share of each batch drawn from each text file, in the same order")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--merges", type=int, default=6000)
    parser.add_argument("--most-common", type=int, default=30000, help="the tokeniser is built from this many of the most frequent words")
    parser.add_argument("--max-steps", type=int, default=40000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--warm-up-steps", type=int, default=1000)
    parser.add_argument("--eval-interval", type=int, default=2000)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--rate", type=float, default=0.15, help="share of tokens the model must predict")
    parser.add_argument("--held-out", type=int, default=1000, help="sentences of each text file kept out of training to measure the loss")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    pretrain(**vars(args))
