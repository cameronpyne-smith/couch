import numpy as np

from projects.volatility_predictor.bands import band_offsets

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
