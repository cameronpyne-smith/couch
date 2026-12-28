import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from projects.volatility_predictor.bands import edge_shifts, log_edges, share_offsets
from projects.volatility_predictor.baselines import fit_har, har
from projects.volatility_predictor.inputs import input_scale, inputs, market_volatility
from projects.volatility_predictor.network import SHARES, BandNetwork, band_loss
from projects.volatility_predictor.scores import band_report, full_report
from projects.volatility_predictor.targets import with_targets
from projects.volatility_predictor.train import train

DAYS = 22

def evaluate(network, windows, targets):
    with torch.no_grad():
        edges = network(windows)
    report = band_report(edges.numpy(), targets.numpy())
    report["pinball loss"] = band_loss(edges, targets, SHARES).item()
    return {name: float(value) for name, value in report.items()}

def prepare(frame, market, weights, blocks):
    table, keep = inputs(frame, market, DAYS, blocks)
    return {
        "inputs": table,
        "targets": np.log(frame["target"].to_numpy()[keep]),
        "today": np.log(frame["volatility"].to_numpy()[keep]),
        "har": har(frame, weights)[keep],
        "year": frame["date"].dt.year.to_numpy()[keep],
    }

def compare(network, part, offsets, cuts):
    shares = SHARES.tolist()
    with torch.no_grad():
        edges = network(torch.from_numpy(part["inputs"])).numpy().astype(np.float64)
    return {
        "network": full_report(edges, part["targets"], part["today"], cuts, shares),
        "HAR": full_report(log_edges(part["har"], offsets), part["targets"], part["today"], cuts, shares),
    }

def show(results):
    for part, models in results.items():
        print(part)
        for stretch in ("all", "calm", "middle", "stormy"):
            for model, report in models.items():
                numbers = report[stretch]
                coverage = " / ".join(f"{numbers[f'coverage {band}']:.3f}" for band in ("50%", "80%", "95%"))
                width = " / ".join(f"{numbers[f'width {band}']:.3f}" for band in ("50%", "80%", "95%"))
                print(f"  {stretch:7s} {model:8s} loss {numbers['pinball loss']:.4f}  coverage {coverage}  width {width}")

def main(snapshot, out, seed, blocks="own", steps="6000", hidden="64", check="", fall="0"):
    snapshot = Path(snapshot)
    out = Path(out)
    blocks = tuple(blocks.split(","))
    torch.manual_seed(int(seed))
    frames = {
        "train": with_targets(pd.read_parquet(snapshot / "train.parquet")),
        "unseen shares": with_targets(pd.read_parquet(snapshot / "unseen_shares.parquet")),
        "unseen period": with_targets(pd.read_parquet(snapshot / "unseen_period.parquet")),
    }
    markets = {
        "train": market_volatility(frames["train"]),
        "unseen shares": market_volatility(frames["train"]),
        "unseen period": market_volatility(frames["unseen period"]),
    }
    weights = fit_har(frames["train"])
    parts = {name: prepare(frame, markets[name], weights, blocks) for name, frame in frames.items()}
    seen = parts["train"]
    offsets = share_offsets(seen["har"], np.exp(seen["targets"]), SHARES.tolist())
    cuts = np.quantile(seen["today"], [0.2, 0.8])
    held = seen["year"] >= int(check) if check else np.zeros(len(seen["year"]), dtype=bool)
    centre, spread = input_scale(seen["inputs"][~held])
    network = BandNetwork(inputs=seen["inputs"].shape[1], hidden=int(hidden), centre=centre, spread=spread)
    windows = torch.from_numpy(seen["inputs"][~held])
    targets = torch.from_numpy(seen["targets"][~held]).float()
    train(network, windows, targets, steps=int(steps), batch=4096, rate=1e-3, fall=float(fall))
    network.eval()
    if check:
        with torch.no_grad():
            edges = network(torch.from_numpy(seen["inputs"][held])).numpy().astype(np.float64)
        shifts = edge_shifts(edges, seen["targets"][held], SHARES.tolist())
        network.shift.copy_(torch.from_numpy(shifts).float())
    results = {name: compare(network, parts[name], offsets, cuts) for name in ("unseen shares", "unseen period")}
    settings = {"seed": int(seed), "blocks": list(blocks), "steps": int(steps), "hidden": int(hidden), "days": DAYS, "check": int(check) if check else None, "fall": float(fall), "shifts": network.shift.tolist()}
    out.mkdir(parents=True, exist_ok=True)
    torch.save(network.state_dict(), out / "network.pt")
    (out / "report.json").write_text(json.dumps({"settings": settings, "results": results}, indent=2))
    show(results)


if __name__ == "__main__":
    main(*sys.argv[1:])
