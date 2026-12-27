import json

import pandas as pd
import torch

from projects.volatility_predictor.network import BandNetwork
from projects.volatility_predictor.run import evaluate, main

NAMES = [
    "coverage 50%",
    "width 50%",
    "coverage 80%",
    "width 80%",
    "coverage 95%",
    "width 95%",
    "pinball loss",
]


def test_the_evaluation_is_seven_plain_numbers():
    torch.manual_seed(0)
    windows = -4.05 + 0.75 * torch.randn(50, 22)
    report = evaluate(BandNetwork(), windows, windows[:, -1])
    assert list(report) == NAMES
    assert all(type(value) is float for value in report.values())


def test_the_evaluation_does_not_change_the_network():
    torch.manual_seed(0)
    network = BandNetwork()
    before = network.layers[0].weight.clone()
    windows = -4.05 + 0.75 * torch.randn(50, 22)
    evaluate(network, windows, windows[:, -1])
    assert torch.equal(before, network.layers[0].weight)
    assert network.layers[0].weight.grad is None


def small_part(seed):
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for name in ("A", "B", "C"):
        ranges = 0.01 + 0.03 * torch.rand(60, generator=generator)
        rows.append(pd.DataFrame({"market": "us", "name": name, "low": 10.0, "high": 10.0 * (1 + ranges.numpy())}))
    return pd.concat(rows, ignore_index=True)


def test_a_run_saves_the_weights_and_a_report_for_both_held_back_parts(tmp_path, monkeypatch, capsys):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for seed, part in enumerate(("train", "unseen_shares", "unseen_period")):
        small_part(seed).to_parquet(snapshot / f"{part}.parquet")
    quick = lambda network, windows, targets, steps, batch, rate: []
    monkeypatch.setattr("projects.volatility_predictor.run.train", quick)
    out = tmp_path / "out" / "first"
    main(str(snapshot), str(out), "0")
    report = json.loads((out / "report.json").read_text())
    assert list(report) == ["unseen shares", "unseen period"]
    assert list(report["unseen shares"]) == NAMES
    restored = BandNetwork()
    restored.load_state_dict(torch.load(out / "network.pt"))
    assert json.loads(capsys.readouterr().out) == report
