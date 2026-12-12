import torch
from torch import nn

def blend(windows, noise, time):
    return (1 - time) * windows + time * noise

def velocity(windows, noise):
    return noise - windows


class VelocityNetwork(nn.Module):
    def __init__(self, length, hidden=256):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(length + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, length),
        )

    def forward(self, blended, time):
        return self.layers(torch.cat([blended, time], dim=1))
