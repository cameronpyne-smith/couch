import torch
from torch.nn import Linear, ReLU

CENTRE = -4.05
SPREAD = 0.75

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
