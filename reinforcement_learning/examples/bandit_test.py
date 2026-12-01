import math

from reinforcement_learning.examples.bandit import autograd_update, train, update, update_spread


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


def test_autograd_gives_the_hand_derived_update():
    cases = [
        ([0.0, 0.0, 0.0], 0, 0, 0.1, 0.5),
        ([0.3, -1.2, 2.0], 1, 1, 0.5, 0.4),
        ([0.3, -1.2, 2.0], 2, 0, 0.5, 0.7),
        ([0.3, -1.2, 2.0], 2, 1, 0.5, 0.0),
    ]
    for logits, arm, reward, learning_rate, baseline in cases:
        by_hand = update(logits, arm, reward, learning_rate, baseline)
        by_autograd = autograd_update(logits, arm, reward, learning_rate, baseline)
        for expected, actual in zip(by_hand, by_autograd):
            assert math.isclose(expected, actual, abs_tol=1e-12)
