import torch

from projects.market_generator.flow import blend, velocity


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
