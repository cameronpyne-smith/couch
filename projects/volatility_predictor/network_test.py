import torch

from projects.volatility_predictor.network import CENTRE, SPREAD, BandNetwork


def fresh(**sizes):
    torch.manual_seed(0)
    return BandNetwork(**sizes)


def typical(rows, days=22):
    return CENTRE + SPREAD * torch.randn(rows, days)


def test_each_window_gives_seven_edges():
    assert fresh()(typical(5)).shape == (5, 7)


def test_the_sizes_can_be_changed():
    network = fresh(days=10, hidden=8, edges=3)
    assert network(typical(4, days=10)).shape == (4, 3)


def test_a_rows_edges_depend_only_on_that_row():
    network = fresh()
    batch = typical(5)
    assert torch.allclose(network(batch)[:2], network(batch[:2]), atol=1e-6)


def test_a_fresh_network_starts_near_the_typical_log_volatility():
    result = fresh()(torch.full((5, 22), CENTRE))
    assert (result - CENTRE).abs().max() < 1.0


def test_the_inputs_are_scaled_before_the_layers_and_the_outputs_scaled_back():
    network = fresh()
    window = typical(5)
    by_hand = network.layers((window - CENTRE) / SPREAD) * SPREAD + CENTRE
    assert torch.allclose(network(window), by_hand)


def test_the_network_has_the_weights_of_three_layers():
    count = sum(weight.numel() for weight in fresh().parameters())
    assert count == (22 * 64 + 64) + (64 * 64 + 64) + (64 * 7 + 7)


def test_a_loss_on_the_edges_reaches_every_weight():
    network = fresh()
    network(typical(8)).sum().backward()
    assert all(weight.grad is not None for weight in network.parameters())
