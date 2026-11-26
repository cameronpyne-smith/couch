import torch
import torch.nn as nn
import torch.nn.functional as F

from finetune.dpo_test import StandIn
from finetune.sft import IGNORE, answer_loss, hidden_states, token_loss


def test_token_loss_in_chunks_matches_one_pass():
    torch.manual_seed(0)
    head = nn.Linear(7, 11, bias=False)
    head.requires_grad_(False)
    body = nn.Linear(5, 7)
    x = torch.randn(13, 5)
    targets = torch.randint(0, 11, (13,))

    whole = F.cross_entropy(head(body(x)), targets, reduction="sum")
    whole.backward()
    expected = body.weight.grad.clone()
    body.weight.grad = None

    chunked = token_loss(head, body(x), targets, chunk=4)
    chunked.backward()

    assert torch.allclose(chunked, whole)
    assert torch.allclose(body.weight.grad, expected, atol=1e-6)


def test_token_loss_without_gradients():
    head = nn.Linear(7, 11, bias=False)
    states = torch.randn(13, 7)
    targets = torch.randint(0, 11, (13,))
    with torch.no_grad():
        assert torch.allclose(token_loss(head, states, targets, chunk=4), F.cross_entropy(head(states), targets, reduction="sum"))


def test_answer_loss_scores_each_answer_token_from_the_position_before_it():
    torch.manual_seed(0)
    stand_in = StandIn()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    labels = torch.tensor([[IGNORE, IGNORE, 3, 4]])
    hidden = hidden_states(stand_in, input_ids, None)
    assert hidden.shape == (1, 4, 4)
    expected = F.cross_entropy(stand_in.lm_head(hidden[0, 1:3]), torch.tensor([3, 4]), reduction="sum")
    assert torch.allclose(answer_loss(stand_in, hidden, labels), expected)


def test_answer_loss_is_zero_for_a_row_with_no_answer():
    torch.manual_seed(0)
    stand_in = StandIn()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    labels = torch.tensor([[IGNORE, IGNORE, IGNORE, IGNORE]])
    hidden = hidden_states(stand_in, input_ids, None)
    assert answer_loss(stand_in, hidden, labels).item() == 0.0
