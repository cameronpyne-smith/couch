import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from projects.volatility_predictor.inputs import inputs, market_volatility
from projects.volatility_predictor.network import BandNetwork
from projects.volatility_predictor.targets import with_volatility

COLUMNS = ["low 95%", "low 80%", "low 50%", "middle", "high 50%", "high 80%", "high 95%"]


def load_network(run):
    run = Path(run)
    settings = json.loads((run / "report.json").read_text())["settings"]
    state = torch.load(run / "network.pt")
    network = BandNetwork(inputs=state["centre"].shape[0], hidden=settings["hidden"])
    network.load_state_dict(state)
    return network.eval(), settings


def thin(prices, day, days=22):
    counts = prices.groupby("date").size().sort_index().loc[:day]
    return bool(counts.iloc[-1] < 0.5 * counts.iloc[-days:].median())


def latest_edges(prices, network, settings, day=None):
    day = prices["date"].max() if day is None else pd.Timestamp(day)
    frame = with_volatility(prices[prices["date"] <= day])
    table, keep = inputs(frame, market_volatility(frame), settings["days"], tuple(settings["blocks"]))
    latest = (frame["date"] == day).to_numpy()[keep]
    with torch.no_grad():
        edges = network(torch.from_numpy(table[latest])).numpy().astype(np.float64)
    return frame[keep][latest], edges


def latest_bands(prices, network, settings, day=None):
    rows, edges = latest_edges(prices, network, settings, day)
    bands = pd.DataFrame(np.exp(edges) * 100, columns=COLUMNS, index=rows.index)
    today = (rows["volatility"] * 100).rename("today")
    return pd.concat([rows[["market", "name", "date"]], today, bands], axis=1).reset_index(drop=True)


def main(run, prices, out, day=None):
    network, settings = load_network(run)
    prices = pd.read_parquet(prices)
    bands = latest_bands(prices, network, settings, day)
    bands.to_csv(out, index=False, float_format="%.3f")
    print(f"{len(bands)} shares, bands for the day after {bands['date'].max().date()}, in percent")
    if thin(prices, bands["date"].max()):
        print("warning: under half the usual number of shares traded that day, so the market-wide input is unreliable")
    print(bands.head(10).to_string(index=False, float_format=lambda value: f"{value:.2f}"))


if __name__ == "__main__":
    main(*sys.argv[1:])
