import numpy as np
import torch

from projects.volatility_predictor.network import CENTRE, SHARES, SPREAD, BandNetwork, band_loss
from projects.volatility_predictor.scores import pinball_loss


def fresh(**sizes):
    torch.manual_seed(0)
    return BandNetwork(**sizes)


def typical(rows, days=22):
    return CENTRE + SPREAD * torch.randn(rows, days)


def test_each_window_gives_seven_edges():
    assert fresh()(typical(5)).shape == (5, 7)


def test_the_sizes_can_be_changed():
    network = fresh(inputs=10, hidden=8, edges=3)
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


def test_each_input_column_can_have_its_own_centre_and_spread():
    centre = torch.tensor([0.0, 100.0, -4.0])
    spread = torch.tensor([1.0, 50.0, 0.5])
    network = fresh(inputs=3, centre=centre, spread=spread)
    window = torch.tensor([[0.5, 150.0, -4.5], [-1.0, 0.0, -3.0]])
    by_hand = network.layers((window - centre) / spread) * SPREAD + CENTRE
    assert torch.allclose(network(window), by_hand)


def test_an_extreme_input_is_held_to_ten_spreads():
    network = fresh(inputs=3)
    far = torch.tensor([[CENTRE, CENTRE, CENTRE + 1000 * SPREAD]])
    held = torch.tensor([[CENTRE, CENTRE, CENTRE + 10 * SPREAD]])
    assert torch.allclose(network(far), network(held))


def test_the_centre_and_spread_are_saved_with_the_weights_and_are_not_trained():
    network = fresh(inputs=3, centre=[1.0, 2.0, 3.0], spread=[4.0, 5.0, 6.0])
    saved = network.state_dict()
    assert saved["centre"].tolist() == [1.0, 2.0, 3.0]
    assert saved["spread"].tolist() == [4.0, 5.0, 6.0]
    assert all(weight.shape != (3,) or weight.requires_grad for weight in network.parameters())
    assert len(list(network.parameters())) == 6


def test_the_network_has_the_weights_of_three_layers():
    count = sum(weight.numel() for weight in fresh().parameters())
    assert count == (22 * 64 + 64) + (64 * 64 + 64) + (64 * 7 + 7)


def test_a_loss_on_the_edges_reaches_every_weight():
    network = fresh()
    network(typical(8)).sum().backward()
    assert all(weight.grad is not None for weight in network.parameters())


def random_edges_and_actual(rows=50):
    generator = torch.Generator().manual_seed(0)
    edges = torch.randn(rows, 7, generator=generator, dtype=torch.float64)
    actual = torch.randn(rows, generator=generator, dtype=torch.float64)
    return edges, actual


def test_there_is_one_share_for_each_edge_in_rising_order():
    assert len(SHARES) == 7
    assert (SHARES[1:] > SHARES[:-1]).all()


def test_edges_that_all_equal_the_actual_value_cost_nothing():
    _, actual = random_edges_and_actual()
    edges = actual[:, None].repeat(1, 7)
    assert band_loss(edges, actual, SHARES) == 0.0


def test_the_loss_is_the_average_pinball_loss_over_the_seven_edges():
    edges, actual = random_edges_and_actual()
    by_column = [
        pinball_loss(edges[:, column].numpy(), actual.numpy(), float(SHARES[column]))
        for column in range(7)
    ]
    assert np.isclose(band_loss(edges, actual, SHARES.double()).item(), np.mean(by_column))


def test_the_loss_is_a_single_number():
    edges, actual = random_edges_and_actual()
    assert band_loss(edges, actual, SHARES).shape == torch.Size([])


def test_a_batch_of_seven_days_is_not_mixed_up_with_the_seven_edges():
    edges, actual = random_edges_and_actual(rows=7)
    day_by_day = torch.stack([band_loss(edges[day : day + 1], actual[day : day + 1], SHARES) for day in range(7)])
    assert torch.isclose(band_loss(edges, actual, SHARES), day_by_day.mean())


def test_the_loss_falls_when_the_edges_move_to_the_true_quantiles():
    _, actual = random_edges_and_actual(rows=2000)
    true = torch.quantile(actual, SHARES.double()).repeat(2000, 1)
    assert band_loss(true, actual, SHARES) < band_loss(true + 0.3, actual, SHARES)
    assert band_loss(true, actual, SHARES) < band_loss(true - 0.3, actual, SHARES)


def test_a_new_network_has_no_shift_and_a_set_shift_moves_each_edge():
    torch.manual_seed(0)
    network = BandNetwork()
    windows = -4.05 + 0.75 * torch.randn(5, 22)
    before = network(windows)
    assert torch.equal(network.shift, torch.zeros(7))
    shift = torch.arange(7.0) / 10
    with torch.no_grad():
        network.shift.copy_(shift)
    assert torch.allclose(network(windows), before + shift)
    assert "shift" in network.state_dict()


def crossing_network():
    torch.manual_seed(0)
    network = BandNetwork()
    with torch.no_grad():
        network.layers[-1].weight.zero_()
        network.layers[-1].bias.copy_(torch.tensor([3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0]))
    return network


def test_when_predicting_the_edges_come_out_in_rising_order():
    network = crossing_network().eval()
    edges = network(-4.05 + 0.75 * torch.randn(5, 22))
    assert (edges.diff(dim=1) >= 0).all()


def test_putting_the_edges_in_order_keeps_the_same_seven_values():
    network = crossing_network()
    windows = -4.05 + 0.75 * torch.randn(5, 22)
    as_trained = network(windows)
    predicted = network.eval()(windows)
    assert torch.equal(predicted, as_trained.flip(1))


def test_while_training_the_edges_are_left_as_the_network_made_them():
    network = crossing_network()
    edges = network(-4.05 + 0.75 * torch.randn(5, 22))
    assert (edges.diff(dim=1) < 0).all()


def test_the_edges_are_in_order_after_the_shift_is_added():
    network = BandNetwork().eval()
    with torch.no_grad():
        network.shift.copy_(torch.tensor([5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    edges = network(-4.05 + 0.75 * torch.randn(5, 22))
    assert (edges.diff(dim=1) >= 0).all()
