import math

import torch

from reinforcement_learning.policy_gradient import episode_loss, rewards_to_go


def test_each_move_is_credited_with_its_own_reward_and_those_after_it():
    assert rewards_to_go([1, 0, 2]) == [3, 2, 2]
    assert rewards_to_go([-1, -1, -1, -1]) == [-4, -3, -2, -1]
    assert rewards_to_go([]) == []


def test_the_loss_of_a_game_is_each_move_weighted_by_its_reward_to_go():
    scores = torch.zeros(5, 2, dtype=torch.float64)
    moves = [(0, 1, -1), (1, 1, -1), (2, 1, -1), (3, 1, -1)]
    assert math.isclose(episode_loss(scores, moves).item(), 10 * math.log(0.5))


def test_a_baseline_turns_each_credit_into_better_or_worse_than_usual():
    scores = torch.zeros(5, 2, dtype=torch.float64)
    moves = [(0, 1, -1), (1, 1, -1), (2, 1, -1), (3, 1, -1)]
    loss = episode_loss(scores, moves, [-5.0, -4.0, -3.0, -2.0, 0.0])
    assert math.isclose(loss.item(), -4 * math.log(0.5))
