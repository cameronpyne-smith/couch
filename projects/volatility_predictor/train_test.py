import torch

from projects.volatility_predictor.network import SHARES, BandNetwork, band_loss
from projects.volatility_predictor.train import train


def made_up(rows=2000):
    torch.manual_seed(0)
    windows = -4.05 + 0.75 * torch.randn(rows, 22)
    targets = windows[:, -1] + 0.3 * torch.randn(rows)
    return windows, targets


def trained(steps=200):
    windows, targets = made_up()
    network = BandNetwork()
    before = network.layers[0].weight.clone()
    losses = train(network, windows, targets, steps=steps, batch=256, rate=1e-3)
    return network, before, losses, windows, targets


def test_training_returns_one_loss_for_each_step():
    _, _, losses, _, _ = trained(steps=30)
    assert len(losses) == 30
    assert all(isinstance(loss, float) for loss in losses)


def test_the_loss_falls_during_training():
    _, _, losses, _, _ = trained()
    assert sum(losses[-20:]) / 20 < 0.5 * sum(losses[:20]) / 20


def test_training_changes_the_weights():
    network, before, _, _, _ = trained(steps=30)
    assert not torch.equal(before, network.layers[0].weight)


def test_the_trained_network_scores_better_on_rows_it_was_not_trained_on():
    network, _, _, _, _ = trained()
    torch.manual_seed(1)
    windows = -4.05 + 0.75 * torch.randn(2000, 22)
    targets = windows[:, -1] + 0.3 * torch.randn(2000)
    torch.manual_seed(0)
    untrained = BandNetwork()
    with torch.no_grad():
        after = band_loss(network(windows), targets, SHARES)
        before = band_loss(untrained(windows), targets, SHARES)
    assert after < 0.5 * before


def test_the_trained_edges_come_out_in_rising_order():
    network, _, _, windows, _ = trained(steps=400)
    with torch.no_grad():
        edges = network(windows)
    assert (edges[:, 1:] >= edges[:, :-1]).float().mean() > 0.98


def test_zero_steps_leaves_the_network_alone():
    windows, targets = made_up()
    network = BandNetwork()
    before = network.layers[0].weight.clone()
    assert train(network, windows, targets, steps=0, batch=256, rate=1e-3) == []
    assert torch.equal(before, network.layers[0].weight)
