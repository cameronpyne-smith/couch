import numpy as np
import pytest

from projects.volatility_predictor.scores import (
    band_report,
    coverage,
    edges_loss,
    full_report,
    log_error,
    log_width,
    pinball_loss,
    stretches,
)

ACTUAL = np.array([0.01, 0.02, 0.04])


def test_perfect_predictions_score_zero():
    assert log_error(ACTUAL, ACTUAL) == 0.0


def test_twice_too_high_everywhere_scores_the_log_of_two():
    assert np.isclose(log_error(ACTUAL * 2, ACTUAL), np.log(2))


def test_the_scale_of_the_values_does_not_matter():
    predicted = np.array([0.015, 0.01, 0.05])
    assert np.isclose(log_error(predicted * 10, ACTUAL * 10), log_error(predicted, ACTUAL))


def test_double_and_half_cost_the_same():
    assert np.isclose(log_error(ACTUAL * 2, ACTUAL), log_error(ACTUAL / 2, ACTUAL))


def test_misses_in_opposite_directions_do_not_cancel():
    predicted = np.array([0.02, 0.01])
    actual = np.array([0.01, 0.02])
    assert np.isclose(log_error(predicted, actual), np.log(2))


def test_a_bigger_miss_scores_worse():
    assert log_error(ACTUAL * 3, ACTUAL) > log_error(ACTUAL * 2, ACTUAL)


def test_a_zero_prediction_is_refused():
    with pytest.raises(AssertionError):
        log_error(np.array([0.0, 0.02, 0.04]), ACTUAL)


def test_a_zero_actual_value_is_refused():
    with pytest.raises(AssertionError):
        log_error(ACTUAL, np.array([0.0, 0.02, 0.04]))


VALUES = np.array([1.0, 2.0, 3.0, 4.0])


def test_coverage_is_one_when_every_value_is_inside_its_band():
    assert coverage(VALUES - 1, VALUES + 1, VALUES) == 1.0


def test_coverage_is_zero_when_every_value_is_outside_its_band():
    assert coverage(VALUES + 1, VALUES + 2, VALUES) == 0.0


def test_coverage_is_the_share_of_values_inside():
    lower = np.array([0.0, 0.0, 9.0, 9.0])
    upper = np.array([5.0, 5.0, 10.0, 10.0])
    assert coverage(lower, upper, VALUES) == 0.5


def test_a_value_on_the_edge_of_its_band_counts_as_inside():
    assert coverage(VALUES, VALUES + 1, VALUES) == 1.0
    assert coverage(VALUES - 1, VALUES, VALUES) == 1.0


def test_a_value_below_its_band_and_a_value_above_both_count_as_outside():
    lower = np.array([2.0, 0.0, 0.0, 0.0])
    upper = np.array([9.0, 9.0, 9.0, 3.0])
    assert coverage(lower, upper, VALUES) == 0.5


def test_a_band_with_equal_edges_has_no_width():
    assert log_width(VALUES, VALUES) == 0.0


def test_a_band_from_half_to_double_is_twice_the_log_of_two_wide():
    assert np.isclose(log_width(VALUES / 2, VALUES * 2), 2 * np.log(2))


def test_the_width_does_not_depend_on_the_scale_of_the_values():
    assert np.isclose(log_width(VALUES * 5, VALUES * 20), log_width(VALUES / 2, VALUES * 2))


def test_the_width_is_the_average_over_the_days():
    lower = np.array([1.0, 1.0])
    upper = np.array([1.0, np.exp(2.0)])
    assert np.isclose(log_width(lower, upper), 1.0)


def test_a_zero_lower_edge_is_refused():
    with pytest.raises(AssertionError):
        log_width(np.array([0.0, 1.0]), np.array([1.0, 2.0]))


def test_a_perfect_edge_costs_nothing():
    assert pinball_loss(VALUES, VALUES, 0.1) == 0.0


def test_at_a_low_share_an_edge_below_the_actual_is_cheap_and_one_above_is_dear():
    assert np.isclose(pinball_loss(VALUES - 1, VALUES, 0.1), 0.1)
    assert np.isclose(pinball_loss(VALUES + 1, VALUES, 0.1), 0.9)


def test_at_a_high_share_an_edge_below_the_actual_is_dear_and_one_above_is_cheap():
    assert np.isclose(pinball_loss(VALUES - 1, VALUES, 0.975), 0.975)
    assert np.isclose(pinball_loss(VALUES + 1, VALUES, 0.975), 0.025)


def test_at_a_share_of_one_half_both_directions_cost_the_same():
    assert np.isclose(pinball_loss(VALUES - 1, VALUES, 0.5), pinball_loss(VALUES + 1, VALUES, 0.5))


def test_the_charge_grows_with_the_size_of_the_miss():
    assert np.isclose(pinball_loss(VALUES - 2, VALUES, 0.1), 2 * pinball_loss(VALUES - 1, VALUES, 0.1))


@pytest.mark.parametrize("share", [0.025, 0.1, 0.5, 0.9, 0.975])
def test_the_loss_is_lowest_when_the_edge_is_the_true_quantile(share):
    values = np.random.default_rng(0).normal(size=1000)
    edge = np.quantile(values, share)
    best = pinball_loss(np.full(1000, edge), values, share)
    assert best < pinball_loss(np.full(1000, edge - 0.2), values, share)
    assert best < pinball_loss(np.full(1000, edge + 0.2), values, share)


EDGES = np.tile([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], (10, 1))


def test_the_report_has_a_coverage_and_a_width_for_each_of_the_three_bands():
    report = band_report(EDGES, np.zeros(10))
    assert list(report) == [
        "coverage 50%",
        "width 50%",
        "coverage 80%",
        "width 80%",
        "coverage 95%",
        "width 95%",
    ]


def test_a_value_in_the_middle_is_inside_all_three_bands():
    report = band_report(EDGES, np.zeros(10))
    assert [report[f"coverage {band}"] for band in ("50%", "80%", "95%")] == [1.0, 1.0, 1.0]


def test_each_band_is_made_from_its_own_pair_of_edges():
    report = band_report(EDGES, np.zeros(10))
    assert [report[f"width {band}"] for band in ("50%", "80%", "95%")] == [2.0, 4.0, 6.0]


def test_a_value_between_the_inner_and_middle_edges_misses_only_the_narrowest_band():
    report = band_report(EDGES, np.full(10, 1.5))
    assert [report[f"coverage {band}"] for band in ("50%", "80%", "95%")] == [0.0, 1.0, 1.0]


def test_a_value_beyond_every_edge_misses_all_three_bands():
    report = band_report(EDGES, np.full(10, -3.5))
    assert [report[f"coverage {band}"] for band in ("50%", "80%", "95%")] == [0.0, 0.0, 0.0]


def test_the_coverage_is_the_share_of_rows_inside():
    actual = np.array([0.0] * 5 + [1.5] * 5)
    assert band_report(EDGES, actual)["coverage 50%"] == 0.5


def test_the_width_is_averaged_over_rows():
    edges = EDGES.copy()
    edges[:5, 4] = 3.0
    assert band_report(edges, np.zeros(10))["width 50%"] == 3.0


SEVEN = [0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975]


def test_the_loss_over_edges_is_the_average_pinball_loss_of_the_columns():
    generator = np.random.default_rng(0)
    edges = generator.normal(size=(40, 7))
    actual = generator.normal(size=40)
    by_hand = np.mean([pinball_loss(edges[:, column], actual, SEVEN[column]) for column in range(7)])
    assert np.isclose(edges_loss(edges, actual, SEVEN), by_hand)


def test_the_loss_over_edges_is_zero_when_every_edge_is_the_actual_value():
    actual = np.arange(5.0)
    assert edges_loss(np.tile(actual[:, None], (1, 7)), actual, SEVEN) == 0.0


TODAY = np.array([-6.0, -5.0, -4.0, -3.0, -2.0])


def test_each_day_is_in_exactly_one_stretch():
    masks = stretches(TODAY, (-4.5, -2.5))
    assert masks["calm"].tolist() == [True, True, False, False, False]
    assert masks["middle"].tolist() == [False, False, True, True, False]
    assert masks["stormy"].tolist() == [False, False, False, False, True]


def test_a_day_on_a_cut_point_is_in_the_middle():
    masks = stretches(np.array([-4.5, -2.5]), (-4.5, -2.5))
    assert masks["middle"].tolist() == [True, True]


def test_the_full_report_covers_all_days_and_each_stretch():
    actual = np.array([0.0, 0.0, 1.5, 1.5, 5.0])
    report = full_report(EDGES[:5], actual, TODAY, (-4.5, -2.5), SEVEN)
    assert list(report) == ["all", "calm", "middle", "stormy"]
    assert [report[name]["days"] for name in report] == [5, 2, 2, 1]
    assert report["calm"]["coverage 50%"] == 1.0
    assert report["middle"]["coverage 50%"] == 0.0
    assert report["middle"]["coverage 80%"] == 1.0
    assert report["stormy"]["coverage 95%"] == 0.0
    assert report["all"]["coverage 95%"] == 0.8


def test_each_part_of_the_full_report_has_a_loss_and_plain_numbers():
    actual = np.array([0.0, 0.0, 1.5, 1.5, 5.0])
    report = full_report(EDGES[:5], actual, TODAY, (-4.5, -2.5), SEVEN)
    assert np.isclose(report["all"]["pinball loss"], edges_loss(EDGES[:5], actual, SEVEN))
    assert all(type(value) is float for key, value in report["calm"].items() if key != "days")
