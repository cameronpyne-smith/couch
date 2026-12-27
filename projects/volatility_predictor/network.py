import torch
from torch.nn import Linear, ReLU

CENTRE = -4.05
SPREAD = 0.75
SHARES = torch.tensor([0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975])

class BandNetwork(torch.nn.Module):
    def __init__(self, days=22, hidden=64, edges=7):
        super().__init__()
        self.layers = torch.nn.Sequential(
            Linear(days, hidden),
            ReLU(),
            Linear(hidden, hidden),
            ReLU(),
            Linear(hidden, edges),
        )

    def forward(self, window):
        scaled = (window - CENTRE) / SPREAD
        raw = self.layers(scaled)
        return raw * SPREAD + CENTRE


def band_loss(edges, actual, shares):
    miss = actual[:, None] - edges
    charge = torch.maximum(shares * miss, (shares - 1) * miss)
    return charge.mean()
