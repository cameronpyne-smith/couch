import torch
from torch import nn

from projects.market_generator.windows import add_flags, take_windows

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

def training_loss(network, windows):
    noise = torch.randn_like(windows)
    time = torch.rand(len(windows), 1, device=windows.device)
    blended = blend(windows, noise, time)
    predicted = network(blended, time)
    return nn.functional.mse_loss(predicted, velocity(windows, noise))

def batches_from_windows(windows, batch_size=256):
    def draw():
        rows = torch.randint(len(windows), (batch_size,), device=windows.device)
        return windows[rows]

    return draw


def batches_from_series(series, starts, length, batch_size=256):
    def draw():
        rows = torch.randint(len(starts), (batch_size,), device=starts.device)
        return take_windows(series, starts[rows], length)

    return draw


def batches_with_flags(draw_batch):
    def draw():
        return add_flags(draw_batch())

    return draw


def train(network, draw_batch, steps, learning_rate=1e-3):
    optimiser = torch.optim.AdamW(network.parameters(), lr=learning_rate)
    losses = []
    for _ in range(steps):
        loss = training_loss(network, draw_batch())
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def sample(network, count, length, steps=50, device="cpu"):
    windows = torch.randn(count, length, device=device)
    for step in range(steps):
        time = torch.full((count, 1), 1 - step / steps, device=device)
        windows = windows - network(windows, time) / steps
    return windows
