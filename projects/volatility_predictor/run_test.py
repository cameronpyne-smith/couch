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


def small_part(seed, start="2020-01-06"):
    generator = torch.Generator().manual_seed(seed)
    dates = pd.bdate_range(start, periods=60)
    rows = []
    for name in ("A", "B", "C"):
        ranges = (0.01 + 0.03 * torch.rand(60, generator=generator)).numpy()
        closes = 10.0 * (1 + ranges / 2)
        volume = (1000 * torch.rand(60, generator=generator)).numpy()
        rows.append(
            pd.DataFrame(
                {
                    "market": "us",
                    "name": name,
                    "date": dates,
                    "low": 10.0,
                    "high": 10.0 * (1 + ranges),
                    "close": closes,
                    "volume": volume,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def snapshot_in(tmp_path):
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for seed, part in enumerate(("train", "unseen_shares", "unseen_period")):
        small_part(seed).to_parquet(snapshot / f"{part}.parquet")
    return snapshot


def quick(network, windows, targets, steps, batch, rate, fall):
    return []


def test_a_run_saves_the_weights_and_a_report_for_both_held_back_parts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("projects.volatility_predictor.run.train", quick)
    out = tmp_path / "out" / "first"
    main(str(snapshot_in(tmp_path)), str(out), "0")
    saved = json.loads((out / "report.json").read_text())
    assert saved["settings"] == {"seed": 0, "blocks": ["own"], "steps": 6000, "hidden": 64, "days": 22, "check": None, "fall": 0.0, "shifts": [0.0] * 7}
    assert list(saved["results"]) == ["unseen shares", "unseen period"]
    assert list(saved["results"]["unseen shares"]) == ["network", "HAR"]
    assert list(saved["results"]["unseen shares"]["HAR"]) == ["all", "calm", "middle", "stormy"]
    restored = BandNetwork()
    restored.load_state_dict(torch.load(out / "network.pt"))
    assert "unseen period" in capsys.readouterr().out


def test_a_run_reports_the_network_and_har_on_the_same_days(tmp_path, monkeypatch):
    monkeypatch.setattr("projects.volatility_predictor.run.train", quick)
    out = tmp_path / "out"
    main(str(snapshot_in(tmp_path)), str(out), "0")
    results = json.loads((out / "report.json").read_text())["results"]
    for part in results.values():
        assert part["network"]["all"]["days"] == part["HAR"]["all"]["days"]
        stretch_days = sum(part["HAR"][stretch]["days"] for stretch in ("calm", "middle", "stormy"))
        assert stretch_days == part["HAR"]["all"]["days"]


def test_a_run_with_every_block_sizes_the_network_to_its_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr("projects.volatility_predictor.run.train", quick)
    out = tmp_path / "out"
    main(str(snapshot_in(tmp_path)), str(out), "0", "own,market,returns,volume", "10", "16")
    saved = torch.load(out / "network.pt")
    assert saved["centre"].shape == (69,)
    assert saved["layers.0.weight"].shape == (16, 69)
    assert (saved["spread"] > 0).all()


def test_a_check_year_is_kept_out_of_training_and_sets_the_shifts(tmp_path, monkeypatch):
    seen = []

    def record(network, windows, targets, steps, batch, rate, fall):
        seen.append(len(windows))
        return []

    monkeypatch.setattr("projects.volatility_predictor.run.train", record)
    snapshot = snapshot_in(tmp_path)
    small_part(0, start="2020-11-02").to_parquet(snapshot / "train.parquet")
    main(str(snapshot), str(tmp_path / "all"), "0")
    main(str(snapshot), str(tmp_path / "checked"), "0", "own", "10", "64", "2021")
    assert 0 < seen[1] < seen[0]
    settings = json.loads((tmp_path / "checked" / "report.json").read_text())["settings"]
    assert settings["check"] == 2021
    saved = torch.load(tmp_path / "checked" / "network.pt")
    assert saved["shift"].tolist() == settings["shifts"]
    assert any(shift != 0 for shift in settings["shifts"])
