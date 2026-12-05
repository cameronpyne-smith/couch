import torch

from reinforcement_learning.grpo import clipped_loss, group_advantages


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


def test_clipped_loss_with_no_padding_is_the_mean_clipped_gain():
    old_chosen = torch.zeros(2, 2)
    chosen = torch.log(torch.tensor([[1.5, 1.0], [0.5, 1.1]]))
    advantages = torch.tensor([1.0, -1.0])
    loss = clipped_loss(chosen, old_chosen, advantages, torch.ones(2, 2), 0.2)
    expected = -(1.2 + 1.0 - 0.8 - 1.1) / 4
    assert torch.isclose(loss, torch.tensor(expected))


def test_clipped_loss_ignores_values_at_padded_positions():
    old_chosen = torch.zeros(2, 3)
    chosen = torch.tensor([[0.1, -0.2, 0.0], [0.05, 0.0, 0.0]])
    changed = torch.tensor([[0.1, -0.2, 0.0], [0.05, 3.0, -4.0]])
    advantages = torch.tensor([1.0, -1.0])
    mask = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 0.0]])
    assert torch.equal(
        clipped_loss(chosen, old_chosen, advantages, mask, 0.2),
        clipped_loss(changed, old_chosen, advantages, mask, 0.2),
    )


def test_clipped_loss_does_not_shrink_when_padding_is_added():
    old_chosen = torch.zeros(2, 2)
    chosen = torch.tensor([[0.1, -0.2], [0.05, -0.1]])
    advantages = torch.tensor([1.0, -1.0])
    padding = torch.zeros(2, 2)
    padded = clipped_loss(
        torch.cat([chosen, padding], dim=1),
        torch.cat([old_chosen, padding], dim=1),
        advantages,
        torch.cat([torch.ones(2, 2), padding], dim=1),
        0.2,
    )
    assert torch.isclose(padded, clipped_loss(chosen, old_chosen, advantages, torch.ones(2, 2), 0.2))


def test_clipped_loss_has_no_gradient_for_an_answer_already_past_the_clip():
    old_chosen = torch.zeros(1, 1)
    chosen = torch.log(torch.tensor([[1.5]])).requires_grad_()
    clipped_loss(chosen, old_chosen, torch.tensor([1.0]), torch.ones(1, 1), 0.2).backward()
    assert chosen.grad.item() == 0.0
