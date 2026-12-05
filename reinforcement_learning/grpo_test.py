import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from optimiser import AdamW
from reinforcement_learning.grpo import answer_log_probabilities, answer_mask, clipped_loss, group_advantages, sample_group, update

END = 1
PAD = 0


@pytest.fixture
def model():
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64)
    return Qwen2ForCausalLM(config).eval()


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


def test_answer_mask_covers_tokens_up_to_and_including_the_first_end():
    answers = torch.tensor([[5, 6, END, PAD, PAD], [5, END, 7, END, PAD], [5, 6, 7, 5, 6]])
    expected = torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0]])
    assert torch.equal(answer_mask(answers, [END]), expected)


def test_sample_group_returns_the_prompt_followed_by_one_answer_per_row(model):
    prompt_ids = torch.tensor([[2, 3, 4]])
    ids, mask = sample_group(model, prompt_ids, count=6, max_new_tokens=5, end_ids=[END], pad_id=PAD)
    assert ids.shape[0] == 6
    assert torch.equal(ids[:, :3], prompt_ids.repeat(6, 1))
    assert mask.shape == (6, ids.shape[1] - 3)
    assert torch.all(mask[:, 0] == 1)


def test_answer_log_probabilities_gives_one_value_per_answer_token(model):
    ids = torch.tensor([[2, 3, 4, 5, 6, 7], [2, 3, 4, 7, 6, 5]])
    chosen = answer_log_probabilities(model, ids, prompt_length=3)
    assert chosen.shape == (2, 3)
    assert torch.all(chosen < 0)
    with torch.no_grad():
        first = torch.log_softmax(model(input_ids=ids[:, :3]).logits[0, -1], dim=-1)[5]
    assert torch.isclose(chosen[0, 0], first, atol=1e-5)


def test_tokens_after_the_end_do_not_change_earlier_log_probabilities(model):
    ids = torch.tensor([[2, 3, 4, 5, END, PAD, PAD]])
    changed = torch.tensor([[2, 3, 4, 5, END, 6, 7]])
    with torch.no_grad():
        before = answer_log_probabilities(model, ids, prompt_length=3)
        after = answer_log_probabilities(model, changed, prompt_length=3)
    assert torch.allclose(before[:, :2], after[:, :2], atol=1e-5)


def test_samples_are_drawn_from_the_same_probabilities_we_score_them_with(model):
    model.generation_config.top_k = 2
    model.generation_config.temperature = 0.5
    prompt_ids = torch.tensor([[2, 3, 4]])
    torch.manual_seed(0)
    ids, _ = sample_group(model, prompt_ids, count=4000, max_new_tokens=1, end_ids=[END], pad_id=PAD)
    observed = torch.bincount(ids[:, 3], minlength=8) / 4000
    with torch.no_grad():
        expected = torch.softmax(model(input_ids=prompt_ids).logits[0, -1], dim=-1)
    assert torch.allclose(observed, expected, atol=0.03)


def test_updates_raise_the_mean_reward(model):
    optimiser = AdamW(model.parameters(), learning_rate=1e-2, weight_decay=0.0)
    prompt_ids = torch.tensor([[2, 3, 4]])

    def score(answer):
        return (answer == 5).float().mean().item()

    torch.manual_seed(0)
    means = [update(model, optimiser, prompt_ids, score, count=8, max_new_tokens=6, end_ids=[END], pad_id=PAD, clip=0.2, passes=2) for _ in range(60)]
    assert sum(means[-10:]) / 10 > sum(means[:10]) / 10 + 0.3
