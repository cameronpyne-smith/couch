import math

from reinforcement_learning.bandit import update
from reinforcement_learning.policy_gradient import autograd_update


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
