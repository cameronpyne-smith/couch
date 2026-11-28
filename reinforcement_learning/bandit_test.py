import math

from reinforcement_learning.bandit import train


def test_the_best_arm_ends_with_the_highest_probability():
    results = train([0.2, 0.5, 0.8], 2000, 0.1, seed=0)
    assert results[2] > results[0]
    assert results[2] > results[1]
    assert results[2] > 0.9
    assert math.isclose(sum(results), 1.0)
