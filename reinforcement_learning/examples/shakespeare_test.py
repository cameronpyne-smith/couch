import pytest
import torch

from model import GPT, ModelConfig
from reinforcement_learning.examples.shakespeare import batch_loss, learn, reward, sample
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
    assert [update for update, _, _ in history] == [0, 10, 20, 30]
    assert history[-1][1] > history[0][1] + 0.3
