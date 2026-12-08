import math

import pytest
import torch

from model import cross_entropy
from projects.ordo_enrich.loss import IGNORE, WEIGHTS, masked_cross_entropy, total_loss
from projects.ordo_enrich.data import CLASSES


def test_with_nothing_ignored_it_is_the_plain_cross_entropy():
    torch.manual_seed(0)
    logits, targets = torch.randn(2, 5, 4), torch.randint(0, 4, (2, 5))
    assert masked_cross_entropy(logits, targets).item() == pytest.approx(cross_entropy(logits, targets).item(), abs=1e-6)


def test_an_ignored_position_does_not_change_the_loss():
    torch.manual_seed(0)
    logits, targets = torch.randn(3, 4), torch.tensor([0, 3, 1])
    longer = torch.cat([logits, torch.tensor([[50.0, -50.0, 0.0, 9.0]])])
    padded = torch.cat([targets, torch.tensor([IGNORE])])
    assert masked_cross_entropy(longer, padded).item() == pytest.approx(masked_cross_entropy(logits, targets).item(), abs=1e-6)


def test_all_positions_ignored_gives_zero():
    loss = masked_cross_entropy(torch.randn(2, 3), torch.tensor([IGNORE, IGNORE]))
    assert loss.item() == 0.0


def test_even_scores_cost_the_log_of_the_number_of_choices():
    assert masked_cross_entropy(torch.zeros(6, 4), torch.tensor([0, 1, 2, 3, IGNORE, 0])).item() == pytest.approx(math.log(4), abs=1e-6)


def test_the_total_is_the_weighted_sum_of_the_parts():
    torch.manual_seed(0)
    tag_logits, tags = torch.randn(2, 3, 4), torch.tensor([[0, 1, IGNORE], [2, 2, 0]])
    class_logits, classes = {"difficulty": torch.randn(2, 3)}, {"difficulty": torch.tensor([1, IGNORE])}
    total, parts = total_loss(tag_logits, class_logits, tags, classes, {"tags": 1.0, "difficulty": 0.5})
    assert total.item() == pytest.approx(parts["tags"].item() + 0.5 * parts["difficulty"].item(), abs=1e-6)
    assert parts["difficulty"].item() == pytest.approx(masked_cross_entropy(class_logits["difficulty"][:1], torch.tensor([1])).item(), abs=1e-6)


def test_a_class_with_no_labels_in_the_batch_leaves_the_gradient_finite():
    tag_logits = torch.randn(1, 2, 4, requires_grad=True)
    class_logits = {"difficulty": torch.randn(1, 3, requires_grad=True)}
    total, _ = total_loss(tag_logits, class_logits, torch.tensor([[0, 1]]), {"difficulty": torch.tensor([IGNORE])}, {"tags": 1.0, "difficulty": 0.5})
    total.backward()
    assert torch.isfinite(tag_logits.grad).all()
    assert (class_logits["difficulty"].grad == 0).all()


def test_every_part_of_the_loss_has_a_weight():
    assert set(WEIGHTS) == {"tags", *CLASSES}
