import torch

from projects.market_generator.flow import VelocityNetwork, blend, velocity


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
