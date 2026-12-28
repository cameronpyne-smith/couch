import json

import numpy as np
import pandas as pd
import torch

from projects.volatility_predictor.inputs import inputs, market_volatility
from projects.volatility_predictor.network import BandNetwork
from projects.volatility_predictor.predict import COLUMNS, latest_bands, latest_edges, load_network, main, thin
from projects.volatility_predictor.run import main as run_main
from projects.volatility_predictor.run_test import quick, small_part, snapshot_in
from projects.volatility_predictor.targets import with_targets

ALL = {"days": 22, "blocks": ["own", "market", "returns", "volume"]}


def network_for(blocks):
    torch.manual_seed(0)
    size = {"own": 22, "market": 3, "returns": 22, "volume": 22}
    return BandNetwork(inputs=sum(size[name] for name in blocks)).eval()


def test_the_edges_for_a_day_equal_what_training_builds_for_that_day():
    prices = small_part(0)
    network = network_for(ALL["blocks"])
    trained_on = with_targets(prices)
    table, keep = inputs(trained_on, market_volatility(trained_on), 22, tuple(ALL["blocks"]))
    last_day = trained_on["date"].max()
    chosen = (trained_on["date"] == last_day).to_numpy()[keep]
    with torch.no_grad():
        expected = network(torch.from_numpy(table[chosen])).numpy()
    rows, edges = latest_edges(prices[prices["date"] <= last_day], network, ALL)
    assert (rows["date"] == last_day).all()
    assert np.allclose(edges, expected, atol=1e-6)


def test_there_is_one_row_for_each_share_on_the_latest_day():
    prices = small_part(0)
    bands = latest_bands(prices, network_for(["own"]), {"days": 22, "blocks": ["own"]})
    assert list(bands["name"]) == ["A", "B", "C"]
    assert (bands["date"] == prices["date"].max()).all()
    assert list(bands.columns) == ["market", "name", "date", "today"] + COLUMNS


def test_a_share_that_did_not_trade_on_the_latest_day_is_left_out():
    prices = small_part(0)
    stale = (prices["name"] == "B") & (prices["date"] == prices["date"].max())
    bands = latest_bands(prices[~stale], network_for(["own"]), {"days": 22, "blocks": ["own"]})
    assert list(bands["name"]) == ["A", "C"]


def test_a_share_with_too_little_history_is_left_out():
    prices = small_part(0)
    recent = prices["date"] >= prices["date"].sort_values().unique()[-10]
    short = prices[(prices["name"] != "C") | recent]
    bands = latest_bands(short, network_for(["own"]), {"days": 22, "blocks": ["own"]})
    assert list(bands["name"]) == ["A", "B"]


def test_the_bands_are_percentages_in_rising_order():
    prices = small_part(0)
    network = network_for(["own"])
    settings = {"days": 22, "blocks": ["own"]}
    bands = latest_bands(prices, network, settings)
    _, edges = latest_edges(prices, network, settings)
    assert np.allclose(bands[COLUMNS].to_numpy(), np.exp(edges) * 100)
    assert (np.diff(bands[COLUMNS].to_numpy(), axis=1) >= 0).all()
    assert (bands[COLUMNS].to_numpy() > 0).all()
    last = prices[prices["date"] == prices["date"].max()]
    expected = 100 * np.log(last["high"] / last["low"]) / (2 * np.sqrt(np.log(2)))
    assert np.allclose(bands["today"], expected)


def test_a_saved_run_is_loaded_ready_to_predict(tmp_path, monkeypatch):
    monkeypatch.setattr("projects.volatility_predictor.run.train", quick)
    run_main(str(snapshot_in(tmp_path)), str(tmp_path / "run"), "0", "own,market,returns,volume", "10", "16", "", "0")
    network, settings = load_network(tmp_path / "run")
    assert not network.training
    assert settings["blocks"] == ["own", "market", "returns", "volume"]
    assert network.layers[0].weight.shape == (16, 69)


def test_the_command_writes_one_line_for_each_share(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("projects.volatility_predictor.run.train", quick)
    snapshot = snapshot_in(tmp_path)
    run_main(str(snapshot), str(tmp_path / "run"), "0")
    main(str(tmp_path / "run"), str(snapshot / "unseen_period.parquet"), str(tmp_path / "bands.csv"))
    written = pd.read_csv(tmp_path / "bands.csv")
    assert len(written) == 3
    assert list(written.columns) == ["market", "name", "date", "today"] + COLUMNS
    assert "3 shares" in capsys.readouterr().out


def test_a_chosen_day_ignores_every_later_day():
    prices = small_part(0)
    day = prices["date"].sort_values().unique()[-5]
    network = network_for(ALL["blocks"])
    chosen = latest_bands(prices, network, ALL, day)
    cut_off = latest_bands(prices[prices["date"] <= day], network, ALL)
    assert (chosen["date"] == day).all()
    assert chosen.equals(cut_off)


def test_a_day_with_few_shares_is_called_thin():
    prices = small_part(0)
    last = prices["date"].max()
    few = prices[(prices["date"] < last) | (prices["name"] == "A")]
    assert thin(few, last)
    assert not thin(prices, last)
    assert not thin(few, few["date"].sort_values().unique()[-2])


def test_the_command_warns_on_a_thin_day(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("projects.volatility_predictor.run.train", quick)
    snapshot = snapshot_in(tmp_path)
    run_main(str(snapshot), str(tmp_path / "run"), "0")
    prices = small_part(2)
    last = prices["date"].max()
    prices[(prices["date"] < last) | (prices["name"] == "A")].to_parquet(tmp_path / "few.parquet")
    main(str(tmp_path / "run"), str(tmp_path / "few.parquet"), str(tmp_path / "bands.csv"))
    assert "warning" in capsys.readouterr().out
    main(str(tmp_path / "run"), str(tmp_path / "few.parquet"), str(tmp_path / "bands.csv"), str(prices["date"].sort_values().unique()[-2])[:10])
    assert "warning" not in capsys.readouterr().out
