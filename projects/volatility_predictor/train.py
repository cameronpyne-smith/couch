import torch
from projects.volatility_predictor.network import SHARES, band_loss

def train(network, windows, targets, steps, batch, rate):
    optimiser = torch.optim.AdamW(network.parameters(), lr=rate)
    losses = []
    for _ in range(steps):
        random_rows = torch.randint(0, len(windows), (batch,))
        edges = network(windows[random_rows])
        loss = band_loss(edges, targets[random_rows], SHARES)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        losses.append(loss.item())
    return losses

