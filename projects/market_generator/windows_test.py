import numpy as np
import pytest
import torch

from projects.market_generator.windows import (
    add_flags,
    apply_flags,
    days_before,
    describe,
    flag_history,
    scale,
    stack_shares,
    standardise,
    take_history,
    take_windows,
    windows,
)


def test_ten_returns_cut_to_length_four_give_seven_windows():
    assert windows(np.arange(10.0), 4).shape == (7, 4)


def test_first_and_last_windows_are_the_ends_of_the_series():
    cut = windows(np.arange(10.0), 4)
    assert list(cut[0]) == [0, 1, 2, 3]
    assert list(cut[-1]) == [6, 7, 8, 9]


def test_neighbouring_windows_overlap_by_all_but_one_day():
    cut = windows(np.random.default_rng(0).normal(size=50), 8)
    assert np.array_equal(cut[1][:-1], cut[0][1:])


def test_a_series_exactly_one_window_long_gives_one_window():
    assert windows(np.arange(4.0), 4).shape == (1, 4)


def test_too_few_returns_give_no_windows():
    assert windows(np.arange(3.0), 4).shape == (0, 4)


def test_scaled_returns_have_a_standard_deviation_of_one():
    scaled, spread = scale(np.random.default_rng(0).normal(0, 0.02, size=1000))
    assert scaled.std() == pytest.approx(1.0)


def test_multiplying_back_by_the_spread_undoes_the_scaling():
    returns = np.random.default_rng(0).normal(0, 0.02, size=1000)
    scaled, spread = scale(returns)
    assert np.allclose(scaled * spread, returns)


def test_scale_leaves_the_returns_it_was_given_unchanged():
    returns = np.random.default_rng(0).normal(0, 0.02, size=1000)
    before = returns.copy()
    scale(returns)
    assert np.array_equal(returns, before)


def test_a_series_that_never_moves_cannot_be_scaled():
    with pytest.raises(AssertionError):
        scale(np.zeros(10))


def two_shares():
    rng = np.random.default_rng(0)
    return {"long": rng.normal(0, 0.01, size=10), "short": rng.normal(0, 0.05, size=6)}


def test_stack_shares_joins_every_share_into_one_series():
    series, starts, owners, descriptions = stack_shares(two_shares(), 4)
    assert len(series) == 16
    assert len(starts) == 7 + 3


def test_no_window_crosses_from_one_share_into_the_next():
    series, starts, owners, descriptions = stack_shares(two_shares(), 4)
    assert list(starts) == [0, 1, 2, 3, 4, 5, 6, 10, 11, 12]


def test_a_share_too_short_for_one_window_is_left_out():
    shares = two_shares()
    shares["tiny"] = np.array([0.01, -0.01, 0.02])
    series, starts, owners, descriptions = stack_shares(shares, 4)
    assert len(series) == 16
    assert len(starts) == 10


def test_a_share_left_out_does_not_shift_the_ones_after_it():
    shares = {"tiny": np.array([0.01, -0.01, 0.02]), **two_shares()}
    series, starts, owners, descriptions = stack_shares(shares, 4)
    assert list(starts) == [0, 1, 2, 3, 4, 5, 6, 10, 11, 12]


def test_each_share_is_scaled_by_its_own_spread():
    series, starts, owners, descriptions = stack_shares(two_shares(), 4)
    assert series[:10].std() == pytest.approx(1.0)
    assert series[10:].std() == pytest.approx(1.0)


def test_stacking_no_shares_gives_nothing():
    series, starts, owners, descriptions = stack_shares({}, 4)
    assert len(series) == 0
    assert len(starts) == 0


def test_take_windows_cuts_each_window_from_its_start():
    series, starts, owners, descriptions = stack_shares(two_shares(), 4)
    series, starts = torch.tensor(series), torch.tensor(starts)
    taken = take_windows(series, starts[[0, 7, 9]], 4)
    assert taken.shape == (3, 4)
    assert torch.equal(taken[0], series[0:4])
    assert torch.equal(taken[1], series[10:14])
    assert torch.equal(taken[2], series[12:16])


def test_taking_every_start_matches_cutting_each_share_alone():
    shares = two_shares()
    series, starts, owners, descriptions = stack_shares(shares, 4)
    taken = take_windows(torch.tensor(series), torch.tensor(starts), 4).numpy()
    alone = np.concatenate([windows(scale(returns)[0], 4) for returns in shares.values()])
    assert np.allclose(taken, alone)


def test_add_flags_marks_unchanged_days_with_one_and_the_rest_with_minus_one():
    flagged = add_flags(torch.tensor([[0.5, 0.0, -0.2], [0.0, 0.0, 1.0]]))
    assert flagged.shape == (2, 6)
    assert flagged[:, 3:].tolist() == [[-1.0, 1.0, -1.0], [1.0, 1.0, -1.0]]


def test_add_flags_keeps_the_returns_in_front():
    windows_ = torch.tensor([[0.5, 0.0, -0.2]])
    assert torch.equal(add_flags(windows_)[:, :3], windows_)


def test_add_flags_keeps_the_number_type_of_the_windows():
    assert add_flags(torch.zeros(2, 3, dtype=torch.float32)).dtype == torch.float32


def test_apply_flags_sets_flagged_days_to_exactly_zero():
    flagged = torch.tensor([[0.5, 0.03, -0.2, -1.0, 0.8, -0.9]])
    assert apply_flags(flagged)[0, 1].item() == 0.0
    assert torch.allclose(apply_flags(flagged), torch.tensor([[0.5, 0.0, -0.2]]))


def test_apply_flags_leaves_unflagged_days_alone_even_when_tiny():
    flagged = torch.tensor([[0.001, -1.0]])
    assert apply_flags(flagged).tolist() == [[pytest.approx(0.001)]]


def test_adding_then_applying_flags_gives_back_the_windows():
    windows_ = torch.tensor([[0.5, 0.0, -0.2], [0.0, 0.0, 1.0]])
    assert torch.equal(apply_flags(add_flags(windows_)), windows_)


def test_describe_gives_the_log_of_the_typical_move_and_the_unchanged_rate():
    returns = np.array([0.02, 0.0, -0.02, 0.0, 0.01, -0.01, 0.03, -0.03])
    description = describe(returns)
    assert description.shape == (2,)
    assert description[0] == pytest.approx(np.log(returns.std()))
    assert description[1] == 0.25


def test_doubling_every_return_adds_log_two_to_the_first_value_only():
    returns = np.array([0.02, 0.0, -0.02, 0.0, 0.01, -0.01, 0.03, -0.03])
    once, twice = describe(returns), describe(returns * 2)
    assert twice[0] - once[0] == pytest.approx(np.log(2))
    assert twice[1] == once[1]


def test_a_series_that_never_moves_cannot_be_described():
    with pytest.raises(AssertionError):
        describe(np.zeros(10))


def test_standardise_centres_each_column_and_gives_it_a_spread_of_one():
    descriptions = np.random.default_rng(0).normal([-4.0, 0.05], [0.5, 0.02], size=(200, 2))
    standard, mean, spread = standardise(descriptions)
    assert np.allclose(standard.mean(axis=0), 0)
    assert np.allclose(standard.std(axis=0), 1)


def test_standardise_can_be_undone_with_what_it_returns():
    descriptions = np.random.default_rng(0).normal([-4.0, 0.05], [0.5, 0.02], size=(200, 2))
    standard, mean, spread = standardise(descriptions)
    assert np.allclose(standard * spread + mean, descriptions)


def test_stack_shares_gives_one_owner_for_every_start():
    series, starts, owners, descriptions = stack_shares(two_shares(), 4)
    assert list(owners) == [0] * 7 + [1] * 3


def test_stack_shares_describes_each_share_from_its_unscaled_returns():
    shares = two_shares()
    series, starts, owners, descriptions = stack_shares(shares, 4)
    assert descriptions.shape == (2, 2)
    assert np.allclose(descriptions[0], describe(shares["long"]))
    assert np.allclose(descriptions[1], describe(shares["short"]))


def test_a_share_left_out_takes_no_owner_number():
    shares = {"tiny": np.array([0.01, -0.01, 0.02]), **two_shares()}
    series, starts, owners, descriptions = stack_shares(shares, 4)
    assert list(owners) == [0] * 7 + [1] * 3
    assert np.allclose(descriptions[0], describe(shares["long"]))


def test_stacking_no_shares_gives_no_owners_or_descriptions():
    series, starts, owners, descriptions = stack_shares({}, 4)
    assert len(owners) == 0
    assert descriptions.shape == (0, 2)


def test_days_before_counts_from_the_start_of_each_share():
    shares = {"a": np.arange(1.0, 8.0), "b": np.arange(1.0, 6.0)}
    series, starts, owners, descriptions = stack_shares(shares, 3)
    assert days_before(starts, owners).tolist() == [0, 1, 2, 3, 4, 0, 1, 2]


def test_flag_history_marks_moved_unchanged_and_absent_days():
    past = torch.tensor([[9.0, 0.0, 2.0, 0.0]])
    flagged = flag_history(past, torch.tensor([3]))
    assert flagged.tolist() == [[0.0, 0.0, 2.0, 0.0, 0.0, 1.0, -1.0, 1.0]]


def test_flag_history_with_no_days_is_all_absent():
    flagged = flag_history(torch.ones(2, 4), torch.tensor([0, 0]))
    assert (flagged == 0).all()


def test_take_history_reads_the_days_before_the_start():
    series = torch.arange(1.0, 21.0)
    flagged = take_history(series, torch.tensor([10, 2]), torch.tensor([4, 2]), 4)
    assert flagged[0].tolist() == [7.0, 8.0, 9.0, 10.0, -1.0, -1.0, -1.0, -1.0]
    assert flagged[1].tolist() == [0.0, 0.0, 1.0, 2.0, 0.0, 0.0, -1.0, -1.0]
