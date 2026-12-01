import math

import torch

from reinforcement_learning.bandit import update
from reinforcement_learning.policy_gradient import autograd_update, episode_loss, learn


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


def test_the_loss_of_a_game_is_each_move_weighted_by_its_reward_to_go():
    scores = torch.zeros(5, 2, dtype=torch.float64)
    moves = [(0, 1, -1), (1, 1, -1), (2, 1, -1), (3, 1, -1)]
    assert math.isclose(episode_loss(scores, moves).item(), 10 * math.log(0.5))


def test_learning_brings_games_close_to_the_shortest_path():
    scores, lengths = learn(5, 300, 0.01, seed=0, limit=50)
    assert sum(lengths[-20:]) / 20 < 5
    assert sum(lengths[-20:]) < sum(lengths[:20])
    for square in range(4):
        assert scores[square, 1] > scores[square, 0]


def test_a_baseline_turns_each_credit_into_better_or_worse_than_usual():
    scores = torch.zeros(5, 2, dtype=torch.float64)
    moves = [(0, 1, -1), (1, 1, -1), (2, 1, -1), (3, 1, -1)]
    loss = episode_loss(scores, moves, [-5.0, -4.0, -3.0, -2.0, 0.0])
    assert math.isclose(loss.item(), -4 * math.log(0.5))


def test_a_baseline_rescues_a_run_that_gets_stuck_without_one():
    _, plain = learn(5, 300, 0.05, seed=0, limit=50)
    _, with_baseline = learn(5, 300, 0.05, seed=0, limit=50, use_baseline=True)
    assert sum(plain[-50:]) / 50 == 50
    assert sum(with_baseline[-50:]) / 50 < 5
