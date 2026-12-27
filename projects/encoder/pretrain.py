import json
import math
import os
import shutil
import signal
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pyarrow.parquet as pq
import torch
from tokenizers import Tokenizer

from projects.encoder.benchmark import learning_rate_multiplier
from projects.encoder.loader import CLS_ID, batch_at, batches
from projects.encoder.masking import SEP_ID, mask_tokens
from projects.encoder.model import EncoderConfig, MaskedLanguageModel


@dataclass
class TrainSettings:
    steps: int = 10_000
    batch_size: int = 64
    accumulation: int = 8
    length: int = 512
    learning_rate: float = 1e-3
    warm_up_steps: int = 500
    weight_decay: float = 0.1
    clip: float = 1.0
    mask_rate: float = 0.3
    seed: int = 0
    log_every: int = 10
    evaluate_every: int = 500
    checkpoint_every: int = 500
    keep_every: int = 0
    decay_steps: int = 0


def rate_multiplier(step, settings: TrainSettings) -> float:
    if not settings.decay_steps:
        return learning_rate_multiplier(step, settings.steps, settings.warm_up_steps)
    if step < settings.warm_up_steps:
        return step / settings.warm_up_steps
    return min(1.0, (settings.steps - step) / settings.decay_steps)


def may_continue(saved: dict, settings: TrainSettings, step: int) -> bool:
    wanted = asdict(settings)
    if saved == wanted:
        return True
    same_but_length = {**saved, "steps": wanted["steps"]} == wanted
    still_flat = step <= min(saved["steps"], wanted["steps"]) - wanted["decay_steps"]
    return bool(wanted["decay_steps"]) and same_but_length and still_flat


def optimiser_for(model, settings: TrainSettings):
    decayed = [weights for weights in model.parameters() if weights.dim() >= 2]
    plain = [weights for weights in model.parameters() if weights.dim() < 2]
    groups = [{"params": decayed, "weight_decay": settings.weight_decay}, {"params": plain, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=settings.learning_rate, betas=(0.9, 0.98), eps=1e-6)


def evaluation_set(texts, tokeniser, length, count, vocabulary_size, mask_rate=0.3, seed=0):
    tokens = []
    for text in texts:
        tokens += tokeniser.encode(text, add_special_tokens=False).ids + [SEP_ID]
        if len(tokens) >= count * (length - 1):
            break
    tokens = torch.tensor(tokens).numpy()
    starts = (length - 1) * torch.arange(min(count, len(tokens) // (length - 1)))
    ids = batch_at(tokens, starts, length, CLS_ID)
    return mask_tokens(ids, torch.Generator().manual_seed(seed), vocabulary_size, mask_rate)


def evaluation_loss(model, inputs, labels, batch_size, device):
    model.eval()
    total, scored = 0.0, 0
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
        for start in range(0, len(inputs), batch_size):
            ids, answers = inputs[start : start + batch_size].to(device), labels[start : start + batch_size].to(device)
            count = int((answers != -100).sum())
            total += model(ids, torch.ones_like(ids, dtype=torch.bool), answers).item() * count
            scored += count
    model.train()
    return total / scored


def save_checkpoint(path, model, optimiser, step, place, mask_generator, settings, config):
    state = {"model": model.state_dict(), "optimiser": optimiser.state_dict(), "step": step, "place": place, "mask_generator": mask_generator.get_state(), "settings": asdict(settings), "config": asdict(config)}
    torch.save(state, str(path) + ".part")
    os.replace(str(path) + ".part", path)


def train(settings: TrainSettings, config: EncoderConfig, shards, out, evaluation=None, device="cuda"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(settings.seed)
    model = MaskedLanguageModel(config).to(device)
    optimiser = optimiser_for(model, settings)
    mask_generator = torch.Generator().manual_seed(settings.seed)
    step, place = 0, {"pass": 0, "shard": 0, "batch": 0}
    checkpoint = out / "checkpoint.pt"
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device)
        assert may_continue(state["settings"], settings, state["step"]) and state["config"] == asdict(config), "checkpoint was made with different settings"
        model.load_state_dict(state["model"])
        optimiser.load_state_dict(state["optimiser"])
        mask_generator.set_state(state["mask_generator"].cpu())
        step, place = state["step"], state["place"]
    stream = batches(shards, settings.batch_size, settings.length, settings.seed, place["pass"], place["shard"], place["batch"])
    tokens_per_step = settings.accumulation * settings.batch_size * settings.length
    recent, started = [], time.time()
    while step < settings.steps:
        rate = settings.learning_rate * rate_multiplier(step, settings)
        for group in optimiser.param_groups:
            group["lr"] = rate
        step_loss = 0.0
        for _ in range(settings.accumulation):
            where, ids = next(stream)
            inputs, labels = mask_tokens(ids, mask_generator, config.vocabulary_size, settings.mask_rate)
            inputs, labels = inputs.to(device), labels.to(device)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                loss = model(inputs, torch.ones_like(inputs, dtype=torch.bool), labels) / settings.accumulation
            loss.backward()
            step_loss += loss.item()
        assert math.isfinite(step_loss), f"loss is not finite at step {step}"
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.clip)
        optimiser.step()
        optimiser.zero_grad()
        step += 1
        place = {**where, "batch": where["batch"] + 1}
        recent.append(step_loss)
        line = None
        if step % settings.log_every == 0 or step == settings.steps:
            line = {"step": step, "tokens": step * tokens_per_step, "loss": sum(recent) / len(recent), "learning_rate": rate, "tokens_per_second": len(recent) * tokens_per_step / (time.time() - started)}
            recent, started = [], time.time()
        if evaluation and (step % settings.evaluate_every == 0 or step == settings.steps):
            line = {**(line or {"step": step, "tokens": step * tokens_per_step}), "evaluation_loss": evaluation_loss(model, *evaluation, settings.batch_size, device)}
            started = time.time()
        if line:
            print(json.dumps(line), flush=True)
            with open(out / "log.jsonl", "a") as file:
                file.write(json.dumps(line) + "\n")
        paused = (out / "STOP").exists()
        if step % settings.checkpoint_every == 0 or step == settings.steps or paused:
            save_checkpoint(checkpoint, model, optimiser, step, place, mask_generator, settings, config)
            if settings.keep_every and step % settings.keep_every == 0:
                shutil.copyfile(checkpoint, out / f"step-{step}.pt")
            started = time.time()
        if paused:
            print(f"paused at step {step}", flush=True)
            break
    return model


def held_back_texts(paths):
    for path in paths:
        yield from pq.read_table(path, columns=["text"]).column("text").to_pylist()


if __name__ == "__main__":
    from projects.encoder.ettin import ETTIN_68M
    from projects.encoder.glue import wait_for_free_card

    shards, out, vocabulary, settings_file = sys.argv[1:5]
    settings = TrainSettings(**json.loads(Path(settings_file).read_text()))
    tokeniser = Tokenizer.from_file(vocabulary)
    evaluation = evaluation_set(held_back_texts(sys.argv[5:]), tokeniser, settings.length, 2000, ETTIN_68M.vocabulary_size, settings.mask_rate)
    stop = Path(out) / "STOP"
    Path(out).mkdir(parents=True, exist_ok=True)
    stop.unlink(missing_ok=True)
    for kind in (signal.SIGTERM, signal.SIGINT):
        signal.signal(kind, lambda *_: stop.touch())
    wait_for_free_card()
    train(settings, ETTIN_68M, shards, out, evaluation)
