import copy

import pytest
import torch

from model import GPT, ModelConfig
from reinforcement_learning.examples.shakespeare import batch_loss, chosen_log_probabilities, clipped_loss, divergence, learn, reward, sample
from tokeniser import Tokeniser


@pytest.fixture
def tokeniser():
    return Tokeniser("\nabcde")


@pytest.fixture
def model(tokeniser):
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=tokeniser.vocab_size, block_size=16, n_layer=1, n_head=2, n_embedding_dimension=32, dropout=0.0)
    return GPT(config).eval()


def test_the_reward_is_the_share_of_characters_that_are_e():
    assert reward("eell") == 0.5
    assert reward("abc") == 0.0
    assert reward("eeee") == 1.0


def test_sample_returns_the_prompt_followed_by_length_new_characters(model, tokeniser):
    prompt_ids = torch.tensor([tokeniser.encode("\na")])
    ids = sample(model, prompt_ids, 3, 20)
    assert ids.shape == (3, 22)
    assert (ids[:, :2] == prompt_ids).all()


def test_batch_loss_is_zero_when_every_text_has_the_same_reward(model, tokeniser):
    ids = sample(model, torch.tensor([tokeniser.encode("\n")]), 4, 10)
    loss = batch_loss(model, ids, torch.full((4,), 0.3))
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_a_step_down_the_batch_loss_makes_the_rewarded_text_more_likely(model, tokeniser):
    ids = torch.tensor([tokeniser.encode("\neeee"), tokeniser.encode("\nabcd")])
    rewards = torch.tensor([1.0, 0.0])

    def log_probability(row):
        scores = torch.log_softmax(model(ids[row : row + 1, :-1]), dim=-1)
        return scores.gather(dim=-1, index=ids[row : row + 1, 1:].unsqueeze(-1)).sum().item()

    before = log_probability(0), log_probability(1)
    batch_loss(model, ids, rewards).backward()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter -= 0.01 * parameter.grad
    assert log_probability(0) > before[0]
    assert log_probability(1) < before[1]


def test_learn_raises_the_mean_reward(model, tokeniser):
    validation = torch.tensor(tokeniser.encode("\nabcde" * 20))
    history = learn(model, tokeniser, validation, 31, 16, 15, 1e-2)
    assert [row[0] for row in history] == [0, 10, 20, 30]
    assert history[-1][1] > history[0][1] + 0.3


def test_divergence_is_zero_against_an_identical_copy_and_positive_after_the_model_moves(model, tokeniser):
    reference = copy.deepcopy(model)
    ids = sample(model, torch.tensor([tokeniser.encode("\n")]), 4, 10)
    assert divergence(model, reference, ids).item() == 0.0
    with torch.no_grad():
        for parameter in model.parameters():
            parameter += 0.1 * torch.randn_like(parameter)
    assert divergence(model, reference, ids).item() > 0.0


def gradients(model, loss):
    model.zero_grad()
    loss.backward()
    return torch.cat([parameter.grad.flatten() for parameter in model.parameters() if parameter.grad is not None])


def test_clipped_loss_starts_at_zero_with_the_gradient_of_batch_loss_per_character(model, tokeniser):
    ids = sample(model, torch.tensor([tokeniser.encode("\n")]), 4, 10)
    rewards = torch.tensor([0.1, 0.4, 0.2, 0.9])
    old_chosen = chosen_log_probabilities(model, ids).detach()
    loss = clipped_loss(model, ids, rewards, old_chosen, 0.2)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    clipped = gradients(model, loss)
    plain = gradients(model, batch_loss(model, ids, rewards))
    assert torch.allclose(clipped, plain / 10, atol=1e-6)


def test_clipped_loss_stops_pushing_a_character_that_has_moved_past_the_clip(model, tokeniser):
    ids = torch.tensor([tokeniser.encode("\nee"), tokeniser.encode("\nab")])
    rewards = torch.tensor([1.0, 0.0])
    now = chosen_log_probabilities(model, ids).detach()
    far = torch.tensor([[-0.5], [0.5]])
    loss = clipped_loss(model, ids, rewards, now + far, 0.2)
    assert loss.item() == pytest.approx(-(0.5 * 1.2 - 0.5 * 0.8) / 2, abs=1e-6)
    assert gradients(model, loss).abs().max().item() == 0.0


def test_clipped_loss_still_corrects_a_character_that_moved_the_wrong_way(model, tokeniser):
    ids = torch.tensor([tokeniser.encode("\nee"), tokeniser.encode("\nab")])
    rewards = torch.tensor([1.0, 0.0])
    now = chosen_log_probabilities(model, ids).detach()
    wrong = torch.tensor([[0.5], [-0.5]])
    loss = clipped_loss(model, ids, rewards, now + wrong, 0.2)
    assert gradients(model, loss).abs().max().item() > 0.0


def test_learn_with_a_clip_and_several_passes_raises_the_mean_reward(model, tokeniser):
    validation = torch.tensor(tokeniser.encode("\nabcde" * 20))
    history = learn(model, tokeniser, validation, 31, 16, 15, 1e-2, clip=0.2, passes=4)
    assert history[-1][1] > history[0][1] + 0.3


def test_a_large_penalty_keeps_learn_near_the_starting_model(model, tokeniser):
    validation = torch.tensor(tokeniser.encode("\nabcde" * 20))
    free = learn(copy.deepcopy(model), tokeniser, validation, 21, 16, 15, 1e-2)
    held = learn(copy.deepcopy(model), tokeniser, validation, 21, 16, 15, 1e-2, penalty=100.0)
    assert held[-1][3] < free[-1][3] / 5
