import math

from reinforcement_learning.bandit import train, update_spread


def test_the_best_arm_ends_with_the_highest_probability():
    results = train([0.2, 0.5, 0.8], 2000, 0.1, seed=0)
    assert results[2] > results[0]
    assert results[2] > results[1]
    assert results[2] > 0.9
    assert math.isclose(sum(results), 1.0)


def test_a_baseline_keeps_the_mean_update_and_lowers_its_variance():
    plain_means, plain_variances = update_spread([0.4, 0.5, 0.6], [0.0, 0.0, 0.0], 0.5, 0.0, 20000, seed=0)
    baseline_means, baseline_variances = update_spread([0.4, 0.5, 0.6], [0.0, 0.0, 0.0], 0.5, 0.5, 20000, seed=0)
    for plain, with_baseline in zip(plain_means, baseline_means):
        assert math.isclose(plain, with_baseline, abs_tol=0.005)
    for plain, with_baseline in zip(plain_variances, baseline_variances):
        assert with_baseline < plain
