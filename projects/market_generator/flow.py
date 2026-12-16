import torch
from torch import nn

from projects.market_generator.windows import (
    add_flags,
    apply_flags,
    flag_history,
    take_history,
    take_windows,
)

def blend(windows, noise, time):
    return (1 - time) * windows + time * noise

def velocity(windows, noise):
    return noise - windows


class VelocityNetwork(nn.Module):
    def __init__(self, length, hidden=256, described=0):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(length + 1 + described, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, length),
        )

    def forward(self, blended, time, description=None):
        inputs = [blended, time]
        if description is not None:
            inputs.append(description)
        return self.layers(torch.cat(inputs, dim=1))


class ConvolutionalVelocityNetwork(nn.Module):
    def __init__(self, hidden=256, described=0, depth=10):
        super().__init__()
        self.enter = nn.Conv1d(2, hidden, 3, padding=1)
        self.told = nn.Sequential(
            nn.Linear(1 + described, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        self.convolutions = nn.ModuleList(
            [
                nn.Conv1d(hidden, hidden, 3, dilation=2**block, padding=2**block)
                for block in range(depth)
            ]
        )
        self.mixes = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(depth)])
        self.leave = nn.Conv1d(hidden, 2, 1)

    def forward(self, blended, time, description=None):
        count = blended.shape[0]
        inputs = [time]
        if description is not None:
            inputs.append(description)
        told = self.told(torch.cat(inputs, dim=1))
        reshaped = blended.view(count, 2, -1)
        hidden = self.enter(reshaped)
        for convolution, mix in zip(self.convolutions, self.mixes):
            informed = hidden + mix(told)[:, :, None]
            hidden = hidden + convolution(nn.functional.silu(informed))
        activated = nn.functional.silu(hidden)
        result = self.leave(activated)
        flattened = result.reshape(count, -1)
        return flattened


def training_loss(network, windows, description=None):
    noise = torch.randn_like(windows)
    time = torch.rand(len(windows), 1, device=windows.device)
    blended = blend(windows, noise, time)
    predicted = network(blended, time, description)
    return nn.functional.mse_loss(predicted, velocity(windows, noise))

def batches_from_windows(windows, batch_size=256):
    def draw():
        rows = torch.randint(len(windows), (batch_size,), device=windows.device)
        return windows[rows], None

    return draw


def batches_from_series(
    series, starts, length, batch_size=256, owners=None, descriptions=None
):
    def draw():
        rows = torch.randint(len(starts), (batch_size,), device=starts.device)
        windows = take_windows(series, starts[rows], length)
        if owners is None:
            return windows, None
        return windows, descriptions[owners[rows]]

    return draw


def batches_with_flags(draw_batch):
    def draw():
        windows, description = draw_batch()
        return add_flags(windows), description

    return draw


def batches_of_mixed_length(
    series, starts, lengths, days_per_batch, owners=None, descriptions=None
):
    drawers = [
        batches_with_flags(
            batches_from_series(
                series, starts, length, days_per_batch // length, owners, descriptions
            )
        )
        for length in lengths
    ]

    def draw():
        return drawers[int(torch.randint(len(drawers), (1,)))]()

    return draw


def longest_fitting(sizes, room):
    fits = sizes[None, :] <= room[:, None]
    return (sizes[None, :] * fits).amax(dim=1)


def batches_with_history(
    series, starts, room, length, sizes, batch_size=256, owners=None, descriptions=None
):
    sizes = torch.tensor(sorted(sizes), device=starts.device)
    widest = int(sizes[-1])
    assert (room >= sizes[0]).all()

    def draw():
        rows = torch.randint(len(starts), (batch_size,), device=starts.device)
        asked = sizes[torch.randint(len(sizes), (batch_size,), device=starts.device)]
        days = longest_fitting(sizes, torch.minimum(asked, room[rows]))
        windows = add_flags(take_windows(series, starts[rows], length))
        history = take_history(series, starts[rows], days, widest)
        if owners is None:
            return windows, history
        return windows, torch.cat([descriptions[owners[rows]], history], dim=1)

    return draw


def train(network, draw_batch, steps, learning_rate=1e-3):
    optimiser = torch.optim.AdamW(network.parameters(), lr=learning_rate)
    losses = []
    for _ in range(steps):
        windows, description = draw_batch()
        loss = training_loss(network, windows, description)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    return losses


@torch.no_grad()
def sample(network, count, length, steps=50, device="cpu", description=None):
    windows = torch.randn(count, length, device=device)
    for step in range(steps):
        time = torch.full((count, 1), 1 - step / steps, device=device)
        windows = windows - network(windows, time, description) / steps
    return windows


@torch.no_grad()
def sample_chain(
    network, count, length, links, sizes, steps=50, device="cpu", description=None, start=None
):
    sizes = torch.tensor(sorted(sizes), device=device)
    widest = int(sizes[-1])
    made = torch.zeros(count, 0, device=device) if start is None else start
    assert made.shape[1] >= sizes[0]
    for _ in range(links):
        room = torch.full((count,), made.shape[1], device=device)
        days = longest_fitting(sizes, room)
        past = nn.functional.pad(made, (widest, 0))[:, made.shape[1] :]
        told = flag_history(past, days)
        if description is not None:
            told = torch.cat([description, told], dim=1)
        window = sample(network, count, 2 * length, steps, device, told)
        made = torch.cat([made, apply_flags(window)], dim=1)
    return made
