import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from finetune.lora import save_lora_adapter
from finetune.sft import IGNORE, MODEL, answer_loss, collate, encode, hidden_states, load_examples, load_model, make_batches
from optimiser import AdamW, clip_gradients
from train import get_learning_rate, log_losses, make_directory


def last_prompt_states(hidden, attention_mask, labels):
    mask = (labels == IGNORE) & (attention_mask == 1)
    count = mask.sum(dim=1)
    positions = count - 1
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    return hidden[rows, positions]


def head_loss(head, states, targets, weights):
    scores = head(states.float()).squeeze(-1)
    return F.binary_cross_entropy_with_logits(
        scores, targets, weight=weights, reduction="sum"
    )


def label_only(ids, labels):
    prompt_length = labels.count(IGNORE)
    return ids[:prompt_length], labels[:prompt_length]


def collate_with_targets(batch, pad_id):
    rows = [(ids, labels) for ids, labels, _, _ in batch]
    input_ids, attention_mask, labels = collate(rows, pad_id)
    targets = torch.tensor([target for _, _, target, _ in batch], dtype=torch.float32)
    weights = torch.tensor([weight for _, _, _, weight in batch], dtype=torch.float32)
    return input_ids, attention_mask, labels, targets, weights


def pair_weights(examples):
    buggy = {
        example["pair"]: len(example["prompt"])
        for example in examples
        if example["kind"] == "real"
    }
    fixed = {
        example["pair"]: len(example["prompt"])
        for example in examples
        if example["kind"] != "real"
    }
    longer = {pair: buggy[pair] >= fixed[pair] for pair in buggy}
    longer_count = sum(longer.values())
    shorter_count = len(longer) - longer_count
    weight = {
        True: len(longer) / (2 * longer_count),
        False: len(longer) / (2 * shorter_count),
    }
    return [weight[longer[example["pair"]]] for example in examples]


def with_targets(encoded, examples, weights):
    assert len(encoded) == len(examples) == len(weights)
    rows = []
    for (ids, labels), example, weight in zip(encoded, examples, weights):
        rows.append((ids, labels, float(example["kind"] == "real"), weight))
    return rows

def group_sizes(group):
    answer_tokens = sum(label != IGNORE for batch in group for _, labels, _, _ in batch for label in labels)
    weights = sum(weight for batch in group for _, _, _, weight in batch)
    return answer_tokens, weights

def combine_losses(answer_sum, head_sum, answer_tokens, weight_total, head_weight):
    total = 0.0
    if answer_tokens != 0:
        total += answer_sum / answer_tokens
    if weight_total != 0:
        total += head_weight * head_sum / weight_total
    return total


def split_by_repo(examples, repos):
    kept = [example for example in examples if example["repo"] not in repos]
    held = [example for example in examples if example["repo"] in repos]
    return kept, held


def to_device(batch, pad_id, device):
    return tuple(tensor.to(device) for tensor in collate_with_targets(batch, pad_id))


def evaluate(model, head, batches, pad_id, device):
    answer_tokens, weight_total = group_sizes(batches)
    answer_sum = 0.0
    head_sum = 0.0
    model.eval()
    with torch.no_grad():
        for batch in batches:
            input_ids, attention_mask, labels, targets, weights = to_device(batch, pad_id, device)
            hidden = hidden_states(model, input_ids, attention_mask)
            answer_sum += answer_loss(model, hidden, labels).item()
            states = last_prompt_states(hidden, attention_mask, labels)
            head_sum += head_loss(head, states, targets, weights).item()
    model.train()
    return answer_sum / max(answer_tokens, 1), head_sum / max(weight_total, 1)


def answer_rows(examples, tokeniser):
    encoded = [encode(example, tokeniser) for example in examples]
    return with_targets(encoded, examples, [0.0] * len(examples))


def pair_rows(examples, tokeniser):
    encoded = [label_only(*encode(example, tokeniser)) for example in examples]
    return with_targets(encoded, examples, pair_weights(examples))


def save(model, head, directory):
    save_lora_adapter(model, directory)
    torch.save(head.state_dict(), directory / "head.pt")


def train(args):
    device = "cuda"
    tokeniser = AutoTokenizer.from_pretrained(args.model)
    pad_id = tokeniser.pad_token_id
    answers, _ = split_by_repo(load_examples(args.answers / "train.jsonl"), args.val_repos)
    pairs, pairs_val = split_by_repo(load_examples(args.pairs), args.val_repos)
    answers_val = load_examples(args.answers / "val.jsonl")
    answers, pairs, answers_val, pairs_val = (examples[: args.limit] for examples in (answers, pairs, answers_val, pairs_val))
    train_rows = answer_rows(answers, tokeniser) + pair_rows(pairs, tokeniser)
    val_rows = answer_rows(answers_val, tokeniser) + pair_rows(pairs_val, tokeniser)
    val_batches = make_batches(val_rows, args.max_tokens, 0)
    batches_per_epoch = len(make_batches(train_rows, args.max_tokens, 0))
    max_steps = args.epochs * -(-batches_per_epoch // args.accumulation)

    layers = range(*args.layers) if args.layers else None
    model, trainable = load_model(args.rank, args.alpha, device, args.model, args.bits, layers)
    if args.checkpoint:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    head = torch.nn.Linear(model.config.hidden_size, 1).to(device)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    head_parameters = list(head.parameters())
    parameters = trainable + head_parameters
    optimiser = AdamW(trainable, weight_decay=0.0)
    head_optimiser = AdamW(head_parameters, weight_decay=0.0)
    directory = make_directory(args.output_dir)
    print("run", directory, "optimiser steps", max_steps, "trainable", sum(p.numel() for p in parameters) / 1e6, "M")
    print("train rows", len(train_rows), "answer", len(answers), "pair", len(pairs), "val rows", len(val_rows), "val pair", len(pairs_val))

    stats = []
    best_val = float("inf")
    step = 0
    tokens = 0
    answer_total = head_total = 0.0
    answer_count = head_count = 0.0
    started = time.time()

    def log(lr):
        nonlocal best_val, answer_total, head_total, answer_count, head_count
        val_answer, val_head = evaluate(model, head, val_batches, pad_id, device)
        val = val_answer + args.head_weight * val_head
        train_answer = answer_total / answer_count if answer_count else float("nan")
        train_head = head_total / head_count if head_count else float("nan")
        answer_total = head_total = 0.0
        answer_count = head_count = 0.0
        if val < best_val:
            best_val = val
            save(model, head, directory)
        stats.append({"step": step, "train_answer": train_answer, "train_head": train_head, "val_answer": val_answer, "val_head": val_head, "val": val, "lr": lr})
        log_losses(stats, directory)
        print(f"step {step} train answer {train_answer:.4f} head {train_head:.4f} val answer {val_answer:.4f} head {val_head:.4f} combined {val:.4f} lr {lr:.2e}")

    log(0.0)
    for epoch in range(args.epochs):
        batches = make_batches(train_rows, args.max_tokens, epoch + 1)
        for start in range(0, len(batches), args.accumulation):
            group = batches[start : start + args.accumulation]
            answer_tokens, weight_total = group_sizes(group)
            for batch in group:
                input_ids, attention_mask, labels, targets, weights = to_device(batch, pad_id, device)
                hidden = hidden_states(model, input_ids, attention_mask)
                answer_sum = answer_loss(model, hidden, labels)
                states = last_prompt_states(hidden, attention_mask, labels)
                head_sum = head_loss(head, states, targets, weights)
                combine_losses(answer_sum, head_sum, answer_tokens, weight_total, args.head_weight).backward()
                answer_total += answer_sum.item()
                head_total += head_sum.item()
                tokens += int(attention_mask.sum())
            answer_count += answer_tokens
            head_count += weight_total
            lr = get_learning_rate(step, warm_up_steps=args.warmup, max_steps=max_steps, max_learning_rate=args.lr, min_learning_rate=args.lr / 10)
            clip_gradients(parameters, args.clip)
            optimiser.learning_rate = lr
            head_optimiser.learning_rate = lr * args.head_lr / args.lr
            optimiser.step()
            head_optimiser.step()
            optimiser.zero_grad()
            head_optimiser.zero_grad()
            step += 1
            if step % args.eval_interval == 0:
                log(lr)
        if args.keep_epochs:
            epoch_directory = directory / f"epoch-{epoch + 1}"
            epoch_directory.mkdir()
            save(model, head, epoch_directory)
    if step % args.eval_interval:
        log(lr)

    elapsed = time.time() - started
    print(f"best val {best_val:.4f}")
    print(f"{elapsed:.0f} s, {tokens / elapsed:.0f} tokens/s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=3072)
    parser.add_argument("--accumulation", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--eval-interval", type=int, default=24)
    parser.add_argument("--answers", type=Path, required=True, help="folder with the answer rows' train.jsonl and val.jsonl")
    parser.add_argument("--pairs", type=Path, required=True, help="minimal-pair training file")
    parser.add_argument("--val-repos", type=str, nargs="+", required=True, help="repositories held back whole for validation")
    parser.add_argument("--head-weight", type=float, default=1.0, help="how much the head loss counts against the answer loss")
    parser.add_argument("--head-lr", type=float, default=1e-5, help="peak learning rate for the head; it follows the same warm-up and decay as --lr")
    parser.add_argument("--limit", type=int, help="keep only the first LIMIT rows of each list of examples, for trial runs; must be even")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", type=str, default=MODEL)
    parser.add_argument("--bits", type=int, default=16, choices=(16, 4))
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--keep-epochs", action="store_true", help="also save the adapter and head at the end of every epoch, in epoch-N folders")
    parser.add_argument("--layers", type=int, nargs=2, metavar=("FIRST", "STOP"), help="train LoRA only on blocks FIRST up to but not including STOP; all blocks without it")

    train(parser.parse_args())
