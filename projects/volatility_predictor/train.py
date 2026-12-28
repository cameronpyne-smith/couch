import torch
from projects.volatility_predictor.network import SHARES, band_loss

def train(network, windows, targets, steps, batch, rate, fall=0.0):
    optimiser = torch.optim.AdamW(network.parameters(), lr=rate)
    losses = []
    for step in range(steps):
        lr = rate_at(step, steps, rate, fall)
        for group in optimiser.param_groups:
            group["lr"] = lr
        random_rows = torch.randint(0, len(windows), (batch,))
        edges = network(windows[random_rows])
        loss = band_loss(edges, targets[random_rows], SHARES)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    return losses

def rate_at(step, steps, rate, fall):
    fall_steps = int(steps * fall)
    if (step < steps - fall_steps):
        return rate
    return rate * (steps - step) / fall_steps
