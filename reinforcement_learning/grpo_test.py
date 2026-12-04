import torch

from reinforcement_learning.grpo import group_advantages


def test_each_answer_is_compared_with_its_own_group():
    rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]])
    expected = torch.tensor([[1.5, -0.5, -0.5, -0.5], [0.5, 0.5, 0.5, -1.5]])
    assert torch.allclose(group_advantages(rewards), expected, atol=1e-3)


def test_a_group_that_all_scored_the_same_gets_zero_advantages():
    rewards = torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
    assert torch.equal(group_advantages(rewards), torch.zeros(2, 4))


def test_the_scale_of_the_reward_does_not_change_the_advantages():
    rewards = torch.tensor([[3.0, 1.0, 2.0, 0.0]])
    assert torch.allclose(group_advantages(rewards), group_advantages(rewards * 100), atol=1e-3)
