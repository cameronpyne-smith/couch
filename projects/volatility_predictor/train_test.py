import torch

from projects.volatility_predictor.network import SHARES, BandNetwork, band_loss
from projects.volatility_predictor.train import rate_at, train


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


def test_the_rate_is_flat_and_then_falls_in_a_straight_line():
    rates = [rate_at(step, 10, 0.5, 0.5) for step in range(10)]
    assert rates[:6] == [0.5] * 6
    assert torch.allclose(torch.tensor(rates[6:]), torch.tensor([0.4, 0.3, 0.2, 0.1]))


def test_with_no_fall_the_rate_never_changes():
    assert [rate_at(step, 10, 0.001, 0.0) for step in range(10)] == [0.001] * 10


def test_a_fall_over_every_step_starts_at_the_full_rate_and_never_reaches_zero():
    rates = [rate_at(step, 4, 0.002, 1.0) for step in range(4)]
    assert rates[0] == 0.002
    assert rates[-1] == 0.002 / 4


def test_with_no_fall_training_matches_one_optimiser_kept_for_every_step():
    windows, targets = made_up(200)
    torch.manual_seed(1)
    trained = BandNetwork()
    train(trained, windows, targets, steps=20, batch=32, rate=1e-3)
    torch.manual_seed(1)
    reference = BandNetwork()
    optimiser = torch.optim.AdamW(reference.parameters(), lr=1e-3)
    for _ in range(20):
        rows = torch.randint(0, len(windows), (32,))
        loss = band_loss(reference(windows[rows]), targets[rows], SHARES)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    assert torch.equal(trained.layers[0].weight, reference.layers[0].weight)


def test_a_fall_changes_where_the_weights_end_up():
    windows, targets = made_up(200)
    ends = []
    for fall in (0.0, 0.5):
        torch.manual_seed(1)
        network = BandNetwork()
        train(network, windows, targets, steps=40, batch=32, rate=1e-3, fall=fall)
        ends.append(network.layers[0].weight.clone())
    assert not torch.equal(ends[0], ends[1])
