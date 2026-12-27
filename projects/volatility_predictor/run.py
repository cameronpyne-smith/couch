import json
import sys
from pathlib import Path
import torch

from projects.volatility_predictor.inputs import load_part
from projects.volatility_predictor.network import SHARES, BandNetwork, band_loss
from projects.volatility_predictor.scores import band_report
from projects.volatility_predictor.train import train

def evaluate(network, windows, targets):
    with torch.no_grad():
        edges = network(windows)
    report = band_report(edges.numpy(), targets.numpy())
    report["pinball loss"] = band_loss(edges, targets, SHARES).item()
    return {name: float(value) for name, value in report.items()}

def main(snapshot, out, seed):
    snapshot = Path(snapshot)
    out = Path(out)
    torch.manual_seed(int(seed))
    windows, targets = load_part(snapshot / "train.parquet")
    network = BandNetwork()
    train(network, windows, targets, steps=6000, batch=4096, rate=1e-3)
    results = {
        "unseen shares": evaluate(network, *load_part(snapshot / "unseen_shares.parquet")),
        "unseen period": evaluate(network, *load_part(snapshot / "unseen_period.parquet")),
    }
    out.mkdir(parents=True, exist_ok=True)
    torch.save(network.state_dict(), out / "network.pt")
    (out / "report.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
