import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from finetune.lora import load_lora_adapter, save_lora_adapter
from finetune.sft import IGNORE, encode, evaluate, hidden_states, load_examples, load_model, make_batches
from optimiser import AdamW, clip_gradients
from finetune.verdict import parse_verdict
from projects.pr_reviews.traces import BREAK, NO_BREAK, VERDICT
from projects.public_bugs.recall import Judge, cache_path, is_break, same_rows, whole_match
from reinforcement_learning.grpo import clipped_loss, group_advantages
from train import make_directory


def rewards(example, sampled, judge):
    if example["kind"] == "clean":
        return [float(is_break(answer) is False) for answer in sampled]
    return [float(bool(is_break(answer)) and judge(example["gold"], answer["text"])) for answer in sampled]


def mixed_groups(split, rows, judge):
    groups = []
    for example, row in zip(split, rows):
        sampled = row["samples"]
        scores = rewards(example, sampled, judge)
        if len(set(scores)) > 1:
            groups.append({"example": example, "texts": [answer["text"] for answer in sampled], "rewards": scores})
    return groups


def sampled_answers(model, tokeniser, example, count, max_new_tokens, temperature, top_p):
    ids, labels = encode(example, tokeniser)
    prompt = torch.tensor([ids[: labels.count(IGNORE)]], device=model.device)
    with torch.no_grad():
        generated = model.generate(prompt, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature, top_p=top_p, num_return_sequences=count, pad_token_id=tokeniser.pad_token_id)
    texts = [tokeniser.decode(row[prompt.shape[1] :], skip_special_tokens=True) for row in generated]
    return [{"text": text, "verdict": parse_verdict(text, VERDICT, (BREAK, NO_BREAK)) or "none", "forced": False, "p_no": 0.5} for text in texts]


def sampled_within_memory(model, tokeniser, example, args):
    size = args.count
    while True:
        try:
            parts = [min(size, args.count - start) for start in range(0, args.count, size)]
            return sum((sampled_answers(model, tokeniser, example, count, args.max_new_tokens, args.temperature, args.top_p) for count in parts), [])
        except torch.OutOfMemoryError:
            if size == 1:
                raise
        size = max(1, size // 2)
        gc.collect()
        torch.cuda.empty_cache()


def run_sample(args):
    tokeniser = AutoTokenizer.from_pretrained(args.model)
    split = load_examples(args.split)
    done = load_examples(args.answers) if args.answers.exists() else []
    assert same_rows(done, split[: len(done)]), f"{args.answers} does not start with the rows of {args.split}"
    model, _ = load_model(args.rank, args.alpha, "cuda", args.model, args.bits)
    load_lora_adapter(model, args.run_dir / "adapter.pt")
    model.eval()
    torch.manual_seed(args.seed + len(done))
    started = time.time()
    with args.answers.open("a") as handle:
        for index, example in enumerate(split):
            if index < len(done):
                continue
            sampled = sampled_within_memory(model, tokeniser, example, args)
            handle.write(json.dumps({"kind": example["kind"], "repo": example["repo"], "number": example["number"], "samples": sampled}) + "\n")
            handle.flush()
            if index % 20 == 0:
                print(f"  {index}/{len(split)} ({time.time() - started:.0f} s)", flush=True)
    print(f"{len(split)} rows, {args.count} answers each, {time.time() - started:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


def load_groups(args):
    split = load_examples(args.split)
    rows = load_examples(args.answers)
    assert same_rows(rows, split), f"{args.answers} is not on {args.split}"
    judge = Judge(cache_path(args.answers, True), whole_match)
    started = time.time()
    groups = mixed_groups(split, rows, judge)
    print(f"{len(rows)} rows, {len(groups)} with both rewarded and unrewarded answers, {judge.calls} new judgements in {time.time() - started:.0f} s", flush=True)
    return groups


def encode_group(group, tokeniser):
    encoded = []
    for text in group["texts"]:
        ids, labels = encode({**group["example"], "answer": text}, tokeniser)
        encoded.append((ids, labels.count(IGNORE)))
    return encoded


def chosen_log_probabilities(model, ids, prompt_length):
    input_ids = torch.tensor([ids], device=model.device)
    hidden = hidden_states(model, input_ids, torch.ones_like(input_ids))
    logits = model.lm_head(hidden[0, prompt_length - 1 : -1]).float()
    targets = input_ids[0, prompt_length:]
    return torch.log_softmax(logits, dim=-1).gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)


def old_log_probabilities(model, encoded_groups):
    with torch.no_grad():
        return [[chosen_log_probabilities(model, ids, prompt_length) for ids, prompt_length in encoded] for encoded in encoded_groups]


def accumulate(model, encoded, old, advantages, clip, answer_norm=None):
    tokens = sum(len(chosen) for chosen in old)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    kept = [parameter.grad for parameter in parameters]
    total = 0.0
    for (ids, prompt_length), old_chosen, advantage in zip(encoded, old, advantages):
        if advantage == 0:
            continue
        chosen = chosen_log_probabilities(model, ids, prompt_length)
        loss = clipped_loss(chosen[None], old_chosen[None], advantage[None], torch.ones_like(chosen)[None], clip) * len(chosen) / tokens
        if answer_norm is None:
            loss.backward()
        else:
            kept = capped(parameters, kept, loss, answer_norm * abs(advantage.item()) * len(chosen) / tokens)
        total += loss.item()
    return total


def capped(parameters, kept, loss, limit):
    for parameter in parameters:
        parameter.grad = None
    loss.backward()
    grads = [parameter.grad for parameter in parameters]
    norm = sum(grad.float().pow(2).sum().item() for grad in grads if grad is not None) ** 0.5
    scale = min(1.0, limit / norm) if norm > 0 else 1.0
    kept = [combined(before, grad, scale) for before, grad in zip(kept, grads)]
    for parameter, grad in zip(parameters, kept):
        parameter.grad = grad
    return kept


def combined(before, grad, scale):
    if grad is None:
        return before
    return grad * scale if before is None else before + grad * scale


def movement(old, new, advantages):
    change = {"raised": [], "lowered": []}
    for old_group, new_group, group in zip(old, new, advantages):
        for old_chosen, new_chosen, advantage in zip(old_group, new_group, group):
            if advantage != 0:
                change["raised" if advantage > 0 else "lowered"].append((new_chosen.sum() - old_chosen.sum()).item())
    return {name: sum(values) / len(values) for name, values in change.items()}


def run_update(args):
    tokeniser = AutoTokenizer.from_pretrained(args.model)
    groups = load_groups(args)
    if args.limit:
        groups = groups[: args.limit]
    encoded_groups = [encode_group(group, tokeniser) for group in groups]

    model, trainable = load_model(args.rank, args.alpha, "cuda", args.model, args.bits)
    load_lora_adapter(model, args.run_dir / "adapter.pt")
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    val_batches = make_batches([encode(example, tokeniser) for example in load_examples(args.val)], args.max_tokens, 0) if args.val else None
    pad_id = tokeniser.pad_token_id
    history = {"groups": len(groups), "answers": sum(len(group["texts"]) for group in groups)}
    if val_batches:
        history["val_before"] = evaluate(model, val_batches, pad_id, "cuda")
        print(f"held-out loss before {history['val_before']:.4f} nats per token", flush=True)

    started = time.time()
    model.train()
    old = old_log_probabilities(model, encoded_groups)
    advantages = [group_advantages(torch.tensor([group["rewards"]], device="cuda"))[0] for group in groups]
    print(f"old log-probabilities {time.time() - started:.0f} s", flush=True)

    directory = make_directory(args.output_dir)
    optimiser = AdamW(trainable, learning_rate=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    history["passes"] = []
    for number in range(args.passes):
        order = list(range(len(groups)))
        rng.shuffle(order)
        total = 0.0
        for start in range(0, len(order), args.accumulation):
            for index in order[start : start + args.accumulation]:
                total += accumulate(model, encoded_groups[index], old[index], advantages[index], args.clip, args.answer_norm)
            clip_gradients(trainable, args.max_norm)
            optimiser.step()
            optimiser.zero_grad()
        history["passes"].append({"loss": total / len(groups), "seconds": time.time() - started})
        print(f"pass {number + 1} mean loss {total / len(groups):.4f} ({time.time() - started:.0f} s)", flush=True)
        save_lora_adapter(model, directory)

    history["movement"] = movement(old, old_log_probabilities(model, encoded_groups), advantages)
    print(f"log-probability change per answer in nats: rewarded {history['movement']['raised']:+.3f}, unrewarded {history['movement']['lowered']:+.3f}", flush=True)
    if val_batches:
        history["val_after"] = evaluate(model, val_batches, pad_id, "cuda")
        print(f"held-out loss after {history['val_after']:.4f} nats per token", flush=True)
    history["peak_gb"] = torch.cuda.max_memory_allocated() / 2**30
    (directory / "history.json").write_text(json.dumps(history, indent=1))
    print(f"run {directory} {time.time() - started:.0f} s, peak {history['peak_gb']:.1f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="group relative policy optimisation in three steps that never share the GPU: sample answers to a file, judge them against the known fix, update from the file")
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample", help="sample several answers per row from an adapter")
    judge = commands.add_parser("judge", help="judge the sampled answers with the local judge and report how many rows can teach")
    update = commands.add_parser("update", help="one round of updates from the judged answers")
    for command in (sample, judge, update):
        command.add_argument("--split", type=Path, required=True, help="the rows the answers are sampled on")
        command.add_argument("--answers", type=Path, required=True, help="the file of sampled answers")
    for command in (sample, update):
        command.add_argument("--run-dir", type=Path, required=True, help="run directory of the adapter that samples the answers")
        command.add_argument("--model", type=str, required=True)
        command.add_argument("--bits", type=int, default=16, choices=(16, 4))
        command.add_argument("--rank", type=int, default=16)
        command.add_argument("--alpha", type=int, default=32)
        command.add_argument("--seed", type=int, default=0)
    sample.add_argument("--count", type=int, default=8)
    sample.add_argument("--max-new-tokens", type=int, default=400)
    sample.add_argument("--temperature", type=float, default=0.7)
    sample.add_argument("--top-p", type=float, default=0.95)
    update.add_argument("--output-dir", type=Path, required=True)
    update.add_argument("--val", type=Path, help="held-out rows whose loss is measured before and after")
    update.add_argument("--lr", type=float, default=3e-5)
    update.add_argument("--passes", type=int, default=2)
    update.add_argument("--clip", type=float, default=0.2)
    update.add_argument("--max-norm", type=float, default=1.0)
    update.add_argument("--answer-norm", type=float, help="largest gradient norm one answer may add, per unit of advantage; unset for no limit")
    update.add_argument("--accumulation", type=int, default=4, help="groups per optimiser step")
    update.add_argument("--max-tokens", type=int, default=3072)
    update.add_argument("--limit", type=int, help="use only the first groups, for a smoke test")
    args = parser.parse_args()

    if args.command == "sample":
        run_sample(args)
    elif args.command == "judge":
        load_groups(args)
    else:
        run_update(args)
