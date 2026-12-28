import torch
from torch.nn import Linear, ReLU

CENTRE = -4.05
SPREAD = 0.75
SHARES = torch.tensor([0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975])

class BandNetwork(torch.nn.Module):
    def __init__(self, inputs=22, hidden=64, edges=7, centre=None, spread=None):
        super().__init__()
        centre = torch.full((inputs,), CENTRE) if centre is None else torch.as_tensor(centre)
        spread = torch.full((inputs,), SPREAD) if spread is None else torch.as_tensor(spread)
        self.register_buffer("centre", centre.float())
        self.register_buffer("spread", spread.float())
        self.register_buffer("shift", torch.zeros(edges))
        self.layers = torch.nn.Sequential(
            Linear(inputs, hidden),
            ReLU(),
            Linear(hidden, hidden),
            ReLU(),
            Linear(hidden, edges),
        )

    def forward(self, window):
        scaled = ((window - self.centre) / self.spread).clamp(-10, 10)
        raw = self.layers(scaled)
        edges = raw * SPREAD + CENTRE + self.shift
        if self.training:
            return edges
        return edges.sort(dim=1).values

def band_loss(edges, actual, shares):
    miss = actual[:, None] - edges
    charge = torch.maximum(shares * miss, (shares - 1) * miss)
    return charge.mean()
