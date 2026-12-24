import math
import json
from dataclasses import replace

import numpy as np
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from projects.encoder.model import EncoderConfig, MaskedLanguageModel
from projects.encoder.pretrain import TrainSettings, evaluation_loss, evaluation_set, optimiser_for, train

TINY = EncoderConfig(vocabulary_size=60, width=32, layers=2, heads=4, inner_width=48)
SETTINGS = TrainSettings(steps=6, batch_size=4, accumulation=2, length=16, learning_rate=3e-3, warm_up_steps=2, log_every=2, evaluate_every=3, checkpoint_every=3)


def write_shards(folder):
    pattern = np.tile(np.arange(4, 14, dtype=np.uint16), 300)
    for number in range(2):
        np.roll(pattern, number).tofile(folder / f"shard-{number:04d}.bin")


def test_weight_decay_applies_to_matrices_and_not_to_gains_or_the_bias():
    model = MaskedLanguageModel(TINY)
    decayed, plain = optimiser_for(model, SETTINGS).param_groups
    assert decayed["weight_decay"] == 0.1 and plain["weight_decay"] == 0.0
    assert all(weights.dim() == 2 for weights in decayed["params"])
    assert any(weights is model.head.bias for weights in plain["params"])
    assert sum(weights.numel() for group in (decayed, plain) for weights in group["params"]) == sum(weights.numel() for weights in model.parameters())


def test_training_on_a_repeating_pattern_beats_knowing_only_which_ten_tokens_occur(tmp_path):
    write_shards(tmp_path)
    train(replace(SETTINGS, steps=200, learning_rate=1e-2, warm_up_steps=10, log_every=10, evaluate_every=1000, checkpoint_every=1000), TINY, tmp_path, tmp_path / "run", device="cpu")
    lines = [json.loads(line) for line in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert lines[0]["loss"] > 3.0 and lines[-1]["loss"] < math.log(10) - 0.3
    assert lines[-1]["tokens"] == 200 * 2 * 4 * 16


def test_stopping_and_resuming_ends_with_the_same_weights_as_never_stopping(tmp_path):
    write_shards(tmp_path)
    straight = train(SETTINGS, TINY, tmp_path, tmp_path / "straight", device="cpu")
    half = replace(SETTINGS, steps=3)
    train(half, TINY, tmp_path, tmp_path / "resumed", device="cpu")
    state = torch.load(tmp_path / "resumed" / "checkpoint.pt")
    assert state["step"] == 3 and state["place"]["batch"] == 6
    state["settings"]["steps"] = 6
    torch.save(state, tmp_path / "resumed" / "checkpoint.pt")
    resumed = train(SETTINGS, TINY, tmp_path, tmp_path / "resumed", device="cpu")
    for ours, theirs in zip(resumed.parameters(), straight.parameters()):
        assert torch.equal(ours, theirs)


def test_the_evaluation_set_is_fixed_and_its_loss_is_logged_and_counts_only_scored_tokens(tmp_path):
    tokeniser = Tokenizer(models.WordLevel({str(number): number for number in range(60)}, unk_token="0"))
    tokeniser.pre_tokenizer = pre_tokenizers.Whitespace()
    texts = [" ".join(str(4 + (number + offset) % 10) for number in range(40)) for offset in range(20)]
    first = evaluation_set(texts, tokeniser, 16, 8, 60)
    again = evaluation_set(texts, tokeniser, 16, 8, 60)
    assert first[0].shape == (8, 16) and torch.equal(first[0], again[0]) and torch.equal(first[1], again[1])
    assert (first[0][:, 0] == 1).all() and (first[1] != -100).any()
    model = MaskedLanguageModel(TINY)
    whole = evaluation_loss(model, *first, batch_size=8, device="cpu")
    in_parts = evaluation_loss(model, *first, batch_size=3, device="cpu")
    assert abs(whole - in_parts) < 1e-5
    write_shards(tmp_path)
    train(SETTINGS, TINY, tmp_path, tmp_path / "run", first, device="cpu")
    lines = [json.loads(line) for line in (tmp_path / "run" / "log.jsonl").read_text().splitlines()]
    assert [line["step"] for line in lines if "evaluation_loss" in line] == [3, 6]


def test_a_stop_file_pauses_with_a_checkpoint_and_the_rerun_finishes_with_the_same_weights(tmp_path):
    write_shards(tmp_path)
    straight = train(SETTINGS, TINY, tmp_path, tmp_path / "straight", device="cpu")
    out = tmp_path / "paused"
    out.mkdir()
    (out / "STOP").touch()
    train(SETTINGS, TINY, tmp_path, out, device="cpu")
    assert torch.load(out / "checkpoint.pt")["step"] == 1
    (out / "STOP").unlink()
    resumed = train(SETTINGS, TINY, tmp_path, out, device="cpu")
    for ours, theirs in zip(resumed.parameters(), straight.parameters()):
        assert torch.equal(ours, theirs)


def test_milestone_copies_are_kept_at_the_chosen_spacing(tmp_path):
    write_shards(tmp_path)
    train(replace(SETTINGS, keep_every=3), TINY, tmp_path, tmp_path / "run", device="cpu")
    assert sorted(path.name for path in (tmp_path / "run").glob("step-*.pt")) == ["step-3.pt", "step-6.pt"]
