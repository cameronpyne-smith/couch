import numpy as np
import pandas as pd

from projects.volatility_predictor.baselines import baseline_scores, fit_har, fixed_guess, har, har_features, recent_average, same_as_today
from projects.volatility_predictor.scores import log_error
from projects.volatility_predictor.targets import with_targets


def stacked(highs, lows):
    dates = pd.bdate_range("2020-01-06", periods=len(highs))
    frame = pd.DataFrame({"date": dates, "high": highs, "low": lows})
    return frame.assign(market="us", name="ONE")


CHANGING = with_targets(stacked([11.0, 12.0, 15.0, 11.0], [10.0, 10.0, 10.0, 10.0]))
STEADY = with_targets(stacked([11.0, 22.0, 33.0, 44.0], [10.0, 20.0, 30.0, 40.0]))


def test_the_fixed_guess_is_one_prediction_for_each_row_all_the_same():
    result = fixed_guess(CHANGING, 0.02)
    assert result.tolist() == [0.02, 0.02, 0.02]


def test_same_as_today_is_todays_volatility():
    assert same_as_today(CHANGING).tolist() == CHANGING["volatility"].tolist()


def test_same_as_today_differs_from_the_target_when_volatility_changes():
    assert log_error(same_as_today(CHANGING), CHANGING["target"].to_numpy()) > 0


def test_same_as_today_scores_zero_when_volatility_never_changes():
    assert np.isclose(log_error(same_as_today(STEADY), STEADY["target"].to_numpy()), 0.0)


def test_the_fixed_guess_scores_zero_only_at_the_true_value():
    actual = STEADY["target"].to_numpy()
    assert np.isclose(log_error(fixed_guess(STEADY, actual[0]), actual), 0.0)
    assert log_error(fixed_guess(STEADY, actual[0] * 2), actual) > 0.5


TWO_SHARES = pd.DataFrame(
    {"market": "us", "name": ["A", "A", "A", "B", "B"], "volatility": [0.01, 0.04, 0.04, 0.2, 0.2]}
)


def test_a_one_day_average_is_same_as_today():
    assert np.allclose(recent_average(CHANGING, 1), same_as_today(CHANGING))


def test_the_average_of_a_constant_share_is_that_constant():
    assert np.allclose(recent_average(STEADY, 2), STEADY["volatility"])


def test_the_average_is_taken_in_logs():
    assert np.isclose(recent_average(TWO_SHARES, 2)[1], 0.02)


def test_the_window_holds_only_the_last_days():
    assert np.isclose(recent_average(TWO_SHARES, 2)[2], 0.04)


def test_a_shares_first_day_uses_only_itself_and_not_the_share_above():
    assert np.isclose(recent_average(TWO_SHARES, 2)[3], 0.2)


def test_a_shares_early_days_use_the_days_there_are():
    assert np.allclose(recent_average(TWO_SHARES, 22)[:2], [0.01, 0.02])


def test_the_same_name_in_two_markets_is_averaged_separately():
    frame = TWO_SHARES.assign(market=["us", "us", "us", "uk", "uk"], name="A")
    assert np.isclose(recent_average(frame, 2)[3], 0.2)


def test_the_features_are_four_numbers_for_each_row():
    assert har_features(CHANGING).shape == (len(CHANGING), 4)


def test_the_first_feature_is_always_one():
    assert har_features(CHANGING)[:, 0].tolist() == [1.0, 1.0, 1.0]


def test_the_second_feature_is_the_log_of_todays_volatility():
    assert np.allclose(har_features(CHANGING)[:, 1], np.log(CHANGING["volatility"]))


def test_on_a_constant_share_all_three_logs_are_the_log_of_that_constant():
    result = har_features(STEADY)
    expected = np.log(STEADY["volatility"].to_numpy())
    for column in (1, 2, 3):
        assert np.allclose(result[:, column], expected)


def test_the_week_and_the_month_differ_once_a_share_has_more_than_a_week():
    long = pd.DataFrame({"market": "us", "name": "A", "volatility": [0.01] * 5 + [0.04] * 5})
    result = har_features(long)
    assert np.isclose(result[-1, 2], np.log(0.04))
    assert np.isclose(result[-1, 3], np.log(0.02))


def wandering(name, start, days=60):
    steps = np.sin(np.arange(days) * 1.3) + np.cos(np.arange(days) * 0.37)
    volatility = start * np.exp(0.3 * steps)
    frame = pd.DataFrame({"market": "us", "name": name, "volatility": volatility})
    return frame.assign(target=frame["volatility"].shift(-1)).iloc[:-1]


WANDERING = pd.concat([wandering("A", 0.01), wandering("B", 0.03)], ignore_index=True)


def test_the_fit_gives_one_weight_for_each_feature():
    assert fit_har(WANDERING).shape == (4,)


def test_a_weight_of_one_on_today_alone_is_same_as_today():
    weights = np.array([0, 1, 0, 0])
    assert np.allclose(har(WANDERING, weights), same_as_today(WANDERING))


def test_a_weight_of_one_on_the_week_alone_is_the_five_day_average():
    weights = np.array([0, 0, 1, 0])
    assert np.allclose(har(WANDERING, weights), recent_average(WANDERING, 5))


def test_the_constant_weight_scales_every_prediction():
    weights = np.array([np.log(2), 1, 0, 0])
    assert np.allclose(har(WANDERING, weights), 2 * same_as_today(WANDERING))


def test_the_fit_recovers_weights_that_made_the_targets():
    true = np.array([-0.2, 0.2, 0.3, 0.45])
    made = WANDERING.assign(target=har(WANDERING, true))
    assert np.allclose(fit_har(made), true)


def test_the_fitted_weights_score_no_worse_than_any_single_window():
    actual = WANDERING["target"].to_numpy()
    fitted = log_error(har(WANDERING, fit_har(WANDERING)), actual)
    for days in (1, 5, 22):
        assert fitted <= log_error(recent_average(WANDERING, days), actual) + 1e-12


IDENTITY = np.array([0, 1, 0, 0])


def test_the_scores_name_all_four_baselines():
    result = baseline_scores(WANDERING, 0.02, IDENTITY)
    assert list(result) == ["fixed guess", "same as today", "10-day average", "HAR"]


def test_each_score_is_that_baselines_log_error():
    actual = WANDERING["target"].to_numpy()
    result = baseline_scores(WANDERING, 0.02, IDENTITY)
    assert result["fixed guess"] == log_error(fixed_guess(WANDERING, 0.02), actual)
    assert result["same as today"] == log_error(same_as_today(WANDERING), actual)
    assert result["10-day average"] == log_error(recent_average(WANDERING, 10), actual)


def test_the_har_score_uses_the_weights_it_is_given():
    result = baseline_scores(WANDERING, 0.02, IDENTITY)
    assert np.isclose(result["HAR"], result["same as today"])


def test_the_fixed_guess_score_uses_the_value_it_is_given():
    near = baseline_scores(WANDERING, 0.02, IDENTITY)["fixed guess"]
    far = baseline_scores(WANDERING, 2.0, IDENTITY)["fixed guess"]
    assert far > near
