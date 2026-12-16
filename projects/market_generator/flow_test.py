import torch

from projects.market_generator.windows import apply_flags
from projects.market_generator.flow import (
    ConvolutionalVelocityNetwork,
    VelocityNetwork,
    batches_from_series,
    batches_from_windows,
    batches_of_mixed_length,
    batches_with_flags,
    batches_with_history,
    blend,
    sample,
    sample_chain,
    train,
    training_loss,
    velocity,
)


def examples():
    generator = torch.Generator().manual_seed(0)
    windows = torch.randn(8, 64, generator=generator)
    noise = torch.randn(8, 64, generator=generator)
    time = torch.rand(8, 1, generator=generator)
    return windows, noise, time


def test_at_time_zero_the_blend_is_the_window():
    windows, noise, time = examples()
    assert torch.allclose(blend(windows, noise, torch.zeros(8, 1)), windows)


def test_at_time_one_the_blend_is_the_noise():
    windows, noise, time = examples()
    assert torch.allclose(blend(windows, noise, torch.ones(8, 1)), noise)


def test_at_time_half_the_blend_is_the_midpoint():
    windows, noise, time = examples()
    halfway = blend(windows, noise, torch.full((8, 1), 0.5))
    assert torch.allclose(halfway, (windows + noise) / 2)


def test_each_row_uses_its_own_time():
    windows, noise, time = examples()
    time = torch.zeros(8, 1)
    time[1] = 1.0
    blended = blend(windows, noise, time)
    assert torch.allclose(blended[0], windows[0])
    assert torch.allclose(blended[1], noise[1])


def test_the_blend_keeps_the_shape_of_the_windows():
    windows, noise, time = examples()
    assert blend(windows, noise, time).shape == (8, 64)


def test_velocity_points_from_the_window_to_the_noise():
    windows, noise, time = examples()
    assert torch.allclose(windows + velocity(windows, noise), noise, atol=1e-6)


def test_stepping_back_along_the_velocity_recovers_the_window():
    windows, noise, time = examples()
    blended = blend(windows, noise, time)
    recovered = blended - time * velocity(windows, noise)
    assert torch.allclose(recovered, windows, atol=1e-6)


def network():
    torch.manual_seed(0)
    return VelocityNetwork(length=64, hidden=32)


def test_network_output_has_the_shape_of_the_windows():
    windows, noise, time = examples()
    assert network()(windows, time).shape == (8, 64)


def test_network_answer_depends_on_the_time():
    windows, noise, time = examples()
    model = network()
    early = model(windows, torch.full((8, 1), 0.1))
    late = model(windows, torch.full((8, 1), 0.9))
    assert not torch.allclose(early, late)


def test_network_handles_each_row_on_its_own():
    windows, noise, time = examples()
    model = network()
    assert torch.allclose(model(windows, time)[0], model(windows[:1], time[:1])[0], atol=1e-6)


def test_network_works_for_other_window_lengths():
    model = VelocityNetwork(length=16, hidden=32)
    assert model(torch.randn(3, 16), torch.rand(3, 1)).shape == (3, 16)


def test_every_parameter_of_the_network_gets_a_gradient():
    windows, noise, time = examples()
    model = network()
    loss = ((model(blend(windows, noise, time), time) - velocity(windows, noise)) ** 2).mean()
    loss.backward()
    assert all(parameter.grad is not None for parameter in model.parameters())
    assert any(parameter.grad.abs().sum() > 0 for parameter in model.parameters())


def bell_curve_windows():
    return torch.randn(2000, 16, generator=torch.Generator().manual_seed(1))


def small_network():
    torch.manual_seed(0)
    return VelocityNetwork(length=16, hidden=64)


def test_training_loss_is_a_single_number():
    assert training_loss(small_network(), bell_curve_windows()).shape == ()


def test_untrained_network_scores_near_two():
    torch.manual_seed(0)
    assert 1.5 < training_loss(small_network(), bell_curve_windows()).item() < 2.5


def test_train_gives_one_loss_per_step():
    assert len(train(small_network(), batches_from_windows(bell_curve_windows()), steps=7)) == 7


def test_training_on_bell_curve_windows_reaches_the_best_possible_loss():
    losses = train(small_network(), batches_from_windows(bell_curve_windows()), steps=1500)
    assert sum(losses[:20]) / 20 > 1.9
    assert 1.5 < sum(losses[-100:]) / 100 < 1.7


def test_training_changes_the_weights():
    model = small_network()
    before = [parameter.clone() for parameter in model.parameters()]
    train(model, batches_from_windows(bell_curve_windows()), steps=5)
    assert any(not torch.equal(old, new) for old, new in zip(before, model.parameters()))


def test_a_fully_predictable_window_trains_well_below_one():
    pattern = torch.linspace(-1.5, 1.5, 16).repeat(500, 1)
    losses = train(small_network(), batches_from_windows(pattern), steps=1500)
    assert sum(losses[-50:]) / 50 < 0.5


def test_sample_gives_the_requested_number_of_windows():
    assert sample(small_network(), 5, 16).shape == (5, 16)


def test_sampling_with_the_exact_velocity_lands_on_the_target():
    target = torch.linspace(-1.5, 1.5, 16)
    samples = sample(lambda blended, time, description: (blended - target) / time, 5, 16)
    assert torch.allclose(samples, target.repeat(5, 1), atol=1e-4)


def test_one_step_with_the_exact_velocity_also_lands_on_the_target():
    target = torch.linspace(-1.5, 1.5, 16)
    samples = sample(lambda blended, time, description: (blended - target) / time, 5, 16, steps=1)
    assert torch.allclose(samples, target.repeat(5, 1), atol=1e-4)


def test_samples_differ_from_each_other():
    samples = sample(small_network(), 2, 16)
    assert not torch.allclose(samples[0], samples[1])


def test_samples_carry_no_gradients():
    assert not sample(small_network(), 2, 16).requires_grad


def test_a_network_trained_on_one_pattern_samples_that_pattern():
    pattern = torch.linspace(-1.5, 1.5, 16)
    model = small_network()
    train(model, batches_from_windows(pattern.repeat(500, 1)), steps=1500)
    samples = sample(model, 20, 16)
    assert (samples - pattern).abs().mean() < 0.15


def test_batches_from_windows_draws_rows_of_the_windows():
    windows = bell_curve_windows()
    batch, description = batches_from_windows(windows, batch_size=32)()
    assert description is None
    assert batch.shape == (32, 16)
    assert all((windows == row).all(dim=1).any() for row in batch)


def test_batches_from_windows_draws_a_different_batch_each_time():
    draw = batches_from_windows(bell_curve_windows(), batch_size=32)
    assert not torch.equal(draw()[0], draw()[0])


def test_batches_from_series_draws_windows_that_start_at_a_valid_start():
    series = torch.arange(100.0)
    starts = torch.tensor([0, 10, 50])
    batch, description = batches_from_series(series, starts, length=4, batch_size=64)()
    assert description is None
    assert batch.shape == (64, 4)
    assert set(batch[:, 0].tolist()) <= {0.0, 10.0, 50.0}
    assert torch.equal(batch[:, 3], batch[:, 0] + 3)


def test_training_from_a_series_lowers_the_loss():
    series = torch.linspace(-1.5, 1.5, 16).repeat(50)
    starts = torch.arange(0, 800 - 16 + 1, 16)
    losses = train(small_network(), batches_from_series(series, starts, length=16), steps=1500)
    assert sum(losses[-50:]) / 50 < 0.5


def test_batches_with_flags_doubles_the_width_of_each_batch():
    draw = batches_with_flags(batches_from_windows(bell_curve_windows(), batch_size=32))
    assert draw()[0].shape == (32, 32)


def test_batches_with_flags_flags_the_unchanged_days():
    windows = torch.tensor([[0.5, 0.0, -0.2, 0.0]]).repeat(10, 1)
    batch, description = batches_with_flags(batches_from_windows(windows, batch_size=4))()
    assert batch[:, 4:].tolist() == [[-1.0, 1.0, -1.0, 1.0]] * 4


def test_a_network_trained_with_flags_samples_exact_zeros_on_the_unchanged_days():
    pattern = torch.tensor([1.0, 0.0, 0.0, -1.0, 0.5, 0.0, -0.5, 1.5])
    torch.manual_seed(0)
    model = VelocityNetwork(length=16, hidden=64)
    draw = batches_with_flags(batches_from_windows(pattern.repeat(500, 1)))
    train(model, draw, steps=1500)
    samples = apply_flags(sample(model, 20, 16))
    assert samples.shape == (20, 8)
    assert (samples[:, [1, 2, 5]] == 0).all()
    assert (samples[:, [0, 3, 4, 6, 7]] != 0).all()
    assert (samples - pattern).abs().mean() < 0.15


def mixed_batches():
    torch.manual_seed(0)
    series = torch.arange(1000.0)
    starts = torch.tensor([0, 100, 400])
    draw = batches_of_mixed_length(series, starts, lengths=[4, 8, 16], days_per_batch=64)
    return [draw()[0] for _ in range(50)]


def test_batches_of_mixed_length_draw_every_length_asked_for_and_no_other():
    assert {batch.shape[1] // 2 for batch in mixed_batches()} == {4, 8, 16}


def test_batches_of_mixed_length_hold_the_same_number_of_days_each():
    assert {batch.shape[0] * (batch.shape[1] // 2) for batch in mixed_batches()} == {64}


def test_batches_of_mixed_length_draw_unbroken_stretches_of_the_series():
    for batch in mixed_batches():
        returns = batch[:, : batch.shape[1] // 2]
        assert set(returns[:, 0].tolist()) <= {0.0, 100.0, 400.0}
        assert torch.equal(returns[:, 1:], returns[:, :-1] + 1)


def test_batches_of_mixed_length_pass_the_description_through():
    series = torch.arange(1000.0)
    starts = torch.tensor([0, 100, 400])
    owners = torch.tensor([0, 0, 1])
    descriptions = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    draw = batches_of_mixed_length(series, starts, [4, 8], 64, owners, descriptions)
    batch, description = draw()
    from_second_share = batch[:, 0] == 400.0
    assert description.shape == (batch.shape[0], 2)
    assert (description[from_second_share] == torch.tensor([3.0, 4.0])).all()
    assert (description[~from_second_share] == torch.tensor([1.0, 2.0])).all()


def described_network():
    torch.manual_seed(0)
    return VelocityNetwork(length=16, hidden=64, described=2)


def test_described_network_output_has_the_shape_of_the_windows():
    model = described_network()
    assert model(torch.randn(8, 16), torch.rand(8, 1), torch.randn(8, 2)).shape == (8, 16)


def test_described_network_answer_depends_on_the_description():
    model = described_network()
    blended, time = torch.randn(8, 16), torch.rand(8, 1)
    first = model(blended, time, torch.full((8, 2), -1.0))
    second = model(blended, time, torch.full((8, 2), 1.0))
    assert not torch.allclose(first, second)


def test_training_loss_accepts_a_description():
    loss = training_loss(described_network(), torch.randn(8, 16), torch.randn(8, 2))
    assert loss.shape == ()


def test_batches_from_series_give_each_window_its_own_shares_description():
    series = torch.arange(100.0)
    starts = torch.tensor([0, 10, 50])
    owners = torch.tensor([0, 0, 1])
    descriptions = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    draw = batches_from_series(series, starts, 4, 64, owners, descriptions)
    batch, description = draw()
    assert description.shape == (64, 2)
    from_second_share = batch[:, 0] == 50.0
    assert (description[from_second_share] == torch.tensor([3.0, 4.0])).all()
    assert (description[~from_second_share] == torch.tensor([1.0, 2.0])).all()


def test_batches_with_flags_pass_the_description_through():
    series = torch.arange(100.0)
    draw = batches_from_series(series, torch.tensor([0, 10]), 4, 8, torch.tensor([0, 1]), torch.tensor([[1.0], [2.0]]))
    batch, description = batches_with_flags(draw)()
    assert batch.shape == (8, 8)
    assert description.shape == (8, 1)


def test_a_network_samples_the_pattern_that_goes_with_each_description():
    rising, falling = torch.linspace(-1.5, 1.5, 16), torch.linspace(1.5, -1.5, 16)
    series = torch.cat([rising, falling])
    starts, owners = torch.tensor([0, 16]), torch.tensor([0, 1])
    descriptions = torch.tensor([[-1.0, 0.5], [1.0, -0.5]])
    model = described_network()
    train(model, batches_from_series(series, starts, 16, 256, owners, descriptions), steps=2000)
    asked = descriptions.repeat_interleave(10, dim=0)
    samples = sample(model, 20, 16, description=asked)
    assert (samples[:10] - rising).abs().mean() < 0.2
    assert (samples[10:] - falling).abs().mean() < 0.2


def counting_series():
    series = torch.arange(1.0, 201.0)
    starts = torch.arange(0, 190)
    return series, starts, starts.clone()


def test_batches_with_history_give_the_days_just_before_each_window():
    series, starts, room = counting_series()
    keep = room >= 8
    draw = batches_with_history(series, starts[keep], room[keep], 4, [8], 64)
    windows, history = draw()
    assert windows.shape == (64, 8)
    assert history.shape == (64, 16)
    assert (history[:, 7] == windows[:, 0] - 1).all()
    assert (history[:, 0] == windows[:, 0] - 8).all()
    assert (history[:, 8:] == -1).all()


def test_batches_with_history_never_reach_back_further_than_the_room():
    series, starts, room = counting_series()
    draw = batches_with_history(series, starts, room, 4, [0, 2, 8], 512)
    windows, history = draw()
    present = (history[:, 8:] != 0).sum(dim=1)
    before = windows[:, 0] - 1
    assert (present <= before).all()
    assert set(present.tolist()) == {0, 2, 8}
    assert (history[:, :8][history[:, 8:] == 0] == 0).all()


def test_batches_with_history_refuse_starts_without_enough_room():
    series, starts, room = counting_series()
    try:
        batches_with_history(series, starts, room, 4, [8], 64)
    except AssertionError:
        return
    assert False


def test_batches_with_history_put_the_share_description_first():
    series, starts, room = counting_series()
    owners = torch.zeros(len(starts), dtype=torch.long)
    draw = batches_with_history(series, starts, room, 4, [0, 8], 32, owners, torch.tensor([[5.0, 6.0]]))
    windows, description = draw()
    assert description.shape == (32, 2 + 16)
    assert (description[:, :2] == torch.tensor([5.0, 6.0])).all()


def test_sample_chain_gives_one_window_per_link():
    torch.manual_seed(0)
    model = VelocityNetwork(8, hidden=16, described=16)
    made = sample_chain(model, 5, 4, 3, [0, 4, 8], steps=4)
    assert made.shape == (5, 12)


def test_sample_chain_with_no_history_places_windows_end_to_end():
    torch.manual_seed(0)
    model = VelocityNetwork(8, hidden=16)
    made = sample_chain(model, 5, 4, 3, [0], steps=4)
    assert made.shape == (5, 12)


def test_sample_chain_keeps_the_starting_window_in_front():
    torch.manual_seed(0)
    model = VelocityNetwork(8, hidden=16, described=8)
    start = torch.randn(5, 4)
    made = sample_chain(model, 5, 4, 2, [4], steps=4, start=start)
    assert made.shape == (5, 12)
    assert (made[:, :4] == start).all()


def test_sample_chain_needs_a_start_when_every_size_needs_history():
    model = VelocityNetwork(8, hidden=16, described=8)
    try:
        sample_chain(model, 5, 4, 2, [4], steps=4)
    except AssertionError:
        return
    assert False


def test_a_chain_continues_the_pattern_of_the_days_before():
    torch.manual_seed(0)
    wave = torch.sin(torch.arange(400.0) * torch.pi / 8) + 2
    series = torch.cat([wave, -wave])
    starts = torch.cat([torch.arange(8, 392), torch.arange(408, 792)])
    room = torch.full((len(starts),), 8)
    model = VelocityNetwork(16, hidden=128, described=16)
    train(model, batches_with_history(series, starts, room, 8, [8], 256), steps=3000)
    start = torch.stack([wave[:8], -wave[:8]])
    made = sample_chain(model, 2, 8, 2, [8], start=start)
    assert (made[0] - wave[:24]).abs().mean() < 0.25
    assert (made[1] + wave[:24]).abs().mean() < 0.25


def test_the_convolutional_network_returns_the_shape_it_was_given_at_any_length():
    torch.manual_seed(0)
    model = ConvolutionalVelocityNetwork(hidden=16)
    for days in (64, 1024):
        blended = torch.randn(4, 2 * days)
        assert model(blended, torch.rand(4, 1)).shape == (4, 2 * days)


def test_the_convolutional_network_registers_every_layer_for_training():
    model = ConvolutionalVelocityNetwork(hidden=16, described=2, depth=2)
    shapes = [tuple(weights.shape) for weights in model.parameters()]
    enter, told = [(16, 2, 3), (16,)], [(16, 3), (16,), (16, 16), (16,)]
    convolutions, mixes = [(16, 16, 3), (16,)] * 2, [(16, 16), (16,)] * 2
    assert shapes == enter + told + convolutions + mixes + [(2, 16, 1), (2,)]


def test_the_convolutional_network_answers_differently_at_a_different_time():
    torch.manual_seed(0)
    model = ConvolutionalVelocityNetwork(hidden=16)
    blended = torch.randn(4, 128)
    early, late = model(blended, torch.full((4, 1), 0.1)), model(blended, torch.full((4, 1), 0.9))
    assert not torch.allclose(early, late)


def test_the_convolutional_network_answers_differently_for_a_different_description():
    torch.manual_seed(0)
    model = ConvolutionalVelocityNetwork(hidden=16, described=2)
    blended, time = torch.randn(4, 128), torch.full((4, 1), 0.5)
    calm, stormy = model(blended, time, torch.zeros(4, 2)), model(blended, time, torch.ones(4, 2))
    assert not torch.allclose(calm, stormy)


def test_the_convolutional_network_tells_each_window_only_its_own_time():
    torch.manual_seed(0)
    model = ConvolutionalVelocityNetwork(hidden=16)
    blended = torch.randn(2, 128)
    time = torch.tensor([[0.2], [0.8]])
    changed = torch.tensor([[0.2], [0.3]])
    first, second = model(blended, time), model(blended, changed)
    assert torch.allclose(first[0], second[0])
    assert not torch.allclose(first[1], second[1])


def moved_days(model, days, day):
    blended = torch.randn(1, 2 * days)
    nudged = blended.clone()
    nudged[0, day] += 1.0
    time = torch.full((1, 1), 0.5)
    change = (model(nudged, time) - model(blended, time)).view(2, days)
    return (change.abs().amax(dim=0) > 0).nonzero().flatten()


def test_one_changed_day_moves_only_the_days_within_reach():
    torch.manual_seed(0)
    model = ConvolutionalVelocityNetwork(hidden=16, depth=3)
    moved = moved_days(model, 64, 32)
    assert moved.min() == 24
    assert moved.max() == 40


def test_each_extra_block_doubles_the_added_reach():
    torch.manual_seed(0)
    model = ConvolutionalVelocityNetwork(hidden=16, depth=5)
    moved = moved_days(model, 128, 64)
    assert moved.min() == 32
    assert moved.max() == 96


def test_the_default_depth_lets_every_day_reach_every_other_in_1024_days():
    torch.manual_seed(0)
    model = ConvolutionalVelocityNetwork(hidden=8)
    moved = moved_days(model, 1024, 0)
    assert moved.min() == 0
    assert moved.max() == 1023


def test_the_convolutional_network_learns_to_remove_noise():
    torch.manual_seed(0)
    wave = torch.sin(torch.arange(64.0) * torch.pi / 8)
    windows = torch.cat([wave, -torch.ones(64)])[None, :].repeat(256, 1)
    model = ConvolutionalVelocityNetwork(hidden=32, depth=4)
    losses = train(model, lambda: (windows, None), steps=300)
    assert sum(losses[-20:]) / 20 < 0.5 * sum(losses[:20]) / 20
