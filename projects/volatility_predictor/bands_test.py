import numpy as np

from projects.volatility_predictor.bands import band, band_offsets, edge_shifts, log_edges, share_offsets
from projects.volatility_predictor.scores import coverage

GENERATOR = np.random.default_rng(0)
ACTUAL = np.exp(GENERATOR.normal(size=1000))
PREDICTED = np.ones(1000)


def test_perfect_predictions_need_no_margin():
    assert band_offsets(ACTUAL, ACTUAL, 0.8).tolist() == [0.0, 0.0]


def test_the_low_offset_is_below_the_high_offset():
    low, high = band_offsets(PREDICTED, ACTUAL, 0.8)
    assert low < 0 < high


def test_a_higher_rate_gives_a_wider_pair():
    narrow = band_offsets(PREDICTED, ACTUAL, 0.5)
    wide = band_offsets(PREDICTED, ACTUAL, 0.95)
    assert wide[0] < narrow[0]
    assert wide[1] > narrow[1]


def test_the_stated_share_of_misses_falls_between_the_offsets():
    misses = np.log(ACTUAL) - np.log(PREDICTED)
    for rate in (0.5, 0.8, 0.95):
        low, high = band_offsets(PREDICTED, ACTUAL, rate)
        share = ((misses >= low) & (misses <= high)).mean()
        assert np.isclose(share, rate, atol=0.01)


def test_the_same_share_is_cut_from_each_end():
    misses = np.log(ACTUAL) - np.log(PREDICTED)
    low, high = band_offsets(PREDICTED, ACTUAL, 0.8)
    assert np.isclose((misses < low).mean(), 0.1, atol=0.01)
    assert np.isclose((misses > high).mean(), 0.1, atol=0.01)


def test_predicting_twice_too_high_everywhere_moves_both_offsets_down_by_the_log_of_two():
    fair = band_offsets(PREDICTED, ACTUAL, 0.8)
    doubled = band_offsets(PREDICTED * 2, ACTUAL, 0.8)
    assert np.allclose(doubled, fair - np.log(2))


FORECASTS = np.array([1.0, 2.0, 4.0])


def test_offsets_of_zero_give_a_band_with_no_width():
    lower, upper = band(FORECASTS, [0.0, 0.0])
    assert lower.tolist() == FORECASTS.tolist()
    assert upper.tolist() == FORECASTS.tolist()


def test_offsets_of_the_log_of_two_give_half_and_double():
    lower, upper = band(FORECASTS, [-np.log(2), np.log(2)])
    assert np.allclose(lower, FORECASTS / 2)
    assert np.allclose(upper, FORECASTS * 2)


def test_the_band_is_wider_in_plain_numbers_for_a_larger_prediction():
    lower, upper = band(FORECASTS, [-0.5, 0.5])
    widths = upper - lower
    assert widths[0] < widths[1] < widths[2]
    assert np.allclose(upper / lower, np.exp(1.0))


def test_offsets_found_on_data_cover_the_stated_share_of_that_data():
    for rate in (0.5, 0.8, 0.95):
        lower, upper = band(PREDICTED, band_offsets(PREDICTED, ACTUAL, rate))
        assert np.isclose(coverage(lower, upper, ACTUAL), rate, atol=0.01)


SEVEN = [0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975]


def test_share_offsets_give_one_offset_for_each_share_in_rising_order():
    offsets = share_offsets(PREDICTED, ACTUAL, SEVEN)
    assert offsets.shape == (7,)
    assert (np.diff(offsets) > 0).all()


def test_share_offsets_agree_with_band_offsets_for_the_same_band():
    offsets = share_offsets(PREDICTED, ACTUAL, SEVEN)
    assert np.allclose(offsets[[1, 5]], band_offsets(PREDICTED, ACTUAL, 0.8))
    assert np.allclose(offsets[[0, 6]], band_offsets(PREDICTED, ACTUAL, 0.95))


def test_log_edges_are_the_log_prediction_plus_each_offset():
    edges = log_edges(FORECASTS, [-1.0, 0.0, 2.0])
    assert edges.shape == (3, 3)
    assert np.allclose(edges[:, 1], np.log(FORECASTS))
    assert np.allclose(edges[:, 2] - edges[:, 0], 3.0)


def test_log_edges_match_the_band_made_from_the_same_offsets():
    offsets = band_offsets(PREDICTED, ACTUAL, 0.8)
    lower, upper = band(PREDICTED, offsets)
    edges = log_edges(PREDICTED, offsets)
    assert np.allclose(edges[:, 0], np.log(lower))
    assert np.allclose(edges[:, 1], np.log(upper))


def test_each_edge_from_share_offsets_has_its_share_of_values_below_it():
    edges = log_edges(PREDICTED, share_offsets(PREDICTED, ACTUAL, SEVEN))
    below = (np.log(ACTUAL)[:, None] < edges).mean(axis=0)
    assert np.allclose(below, SEVEN, atol=0.01)


def test_shifted_edges_have_their_share_of_values_below_them():
    actual = np.log(ACTUAL)
    edges = np.tile(np.linspace(-0.5, 0.5, 7), (1000, 1))
    shifted = edges + edge_shifts(edges, actual, SEVEN)
    below = (actual[:, None] < shifted).mean(axis=0)
    assert np.allclose(below, SEVEN, atol=0.01)


def test_edges_already_at_the_true_quantiles_are_not_shifted():
    actual = np.log(ACTUAL)
    edges = np.tile(np.quantile(actual, SEVEN), (1000, 1))
    assert np.allclose(edge_shifts(edges, actual, SEVEN), 0.0)


def test_each_edge_is_shifted_on_its_own():
    actual = np.log(ACTUAL)
    edges = np.tile(np.quantile(actual, SEVEN), (1000, 1))
    edges[:, 6] -= 0.3
    shifts = edge_shifts(edges, actual, SEVEN)
    assert np.allclose(shifts[:6], 0.0)
    assert np.isclose(shifts[6], 0.3)
