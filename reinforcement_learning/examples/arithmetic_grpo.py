import argparse
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from finetune.lora import save_lora_adapter
from finetune.sft import MODEL, load_model
from optimiser import AdamW
from reinforcement_learning.examples.arithmetic import make_problem, reward
from reinforcement_learning.grpo import update
from train import make_directory


def encode_question(tokeniser, question, device):
    messages = [{"role": "user", "content": question}]
    ids = tokeniser.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=False)
    return torch.tensor([ids], device=device)


def end_ids(tokeniser):
    return sorted({tokeniser.eos_token_id, tokeniser.pad_token_id})


def greedy_answer(model, tokeniser, question, max_new_tokens):
    prompt_ids = encode_question(tokeniser, question, model.device)
    with torch.no_grad():
        ids = model.generate(
            prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_k=None,
            top_p=None,
            repetition_penalty=1.0,
            eos_token_id=end_ids(tokeniser),
            pad_token_id=tokeniser.pad_token_id,
        )
    return tokeniser.decode(ids[0, prompt_ids.shape[1]:], skip_special_tokens=True)


def accuracy(model, tokeniser, problems, max_new_tokens):
    correct = sum(reward(greedy_answer(model, tokeniser, p["question"], max_new_tokens), p["answer"]) for p in problems)
    return correct / len(problems)


def run(args):
    tokeniser = AutoTokenizer.from_pretrained(args.model)
    model, trainable = load_model(args.rank, args.alpha, "cuda", args.model)
    model.eval()
    digits = tuple(args.digits)
    held_out = [make_problem(random.Random(f"held-out {index}"), digits) for index in range(args.problems)]
    held_out_questions = {p["question"] for p in held_out}
    started = time.time()
    history = [{"update": 0, "accuracy": accuracy(model, tokeniser, held_out, args.max_new_tokens)}]
    print(f"digits {digits} update 0 held-out accuracy {history[0]['accuracy']:.3f} ({time.time() - started:.0f} s)", flush=True)
    if not args.updates:
        return

    directory = make_directory(args.output_dir)
    optimiser = AdamW(trainable, learning_rate=args.lr, weight_decay=0.0)
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    recent = []
    for step in range(1, args.updates + 1):
        problem = make_problem(rng, digits)
        while problem["question"] in held_out_questions:
            problem = make_problem(rng, digits)

        def score(answer_ids):
            return reward(tokeniser.decode(answer_ids, skip_special_tokens=True), problem["answer"])

        prompt_ids = encode_question(tokeniser, problem["question"], model.device)
        recent.append(update(model, optimiser, prompt_ids, score, args.count, args.max_new_tokens, end_ids(tokeniser), tokeniser.pad_token_id, args.clip, args.passes))
        if step % args.eval_interval == 0:
            row = {"update": step, "sampled_reward": sum(recent) / len(recent), "accuracy": accuracy(model, tokeniser, held_out, args.max_new_tokens)}
            recent = []
            history.append(row)
            (directory / "history.json").write_text(json.dumps(history, indent=1))
            save_lora_adapter(model, directory)
            print(f"update {step} mean sampled reward {row['sampled_reward']:.3f} held-out accuracy {row['accuracy']:.3f} ({time.time() - started:.0f} s)", flush=True)
    print(f"run {directory} peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=MODEL)
    parser.add_argument("--output-dir", type=Path, default=Path.home() / "training-runs" / "grpo-arithmetic")
    parser.add_argument("--digits", type=int, nargs=2, default=(3, 2))
    parser.add_argument("--problems", type=int, default=200)
    parser.add_argument("--updates", type=int, default=0)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--clip", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--eval-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)

    run(parser.parse_args())
