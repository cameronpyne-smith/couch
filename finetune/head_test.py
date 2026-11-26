import math
from types import SimpleNamespace

import pytest
import torch

from finetune.head import (
    answer_rows,
    collate_with_targets,
    combine_losses,
    evaluate,
    head_loss,
    label_only,
    last_prompt_states,
    pair_rows,
    pair_weights,
    split_by_repo,
    with_targets,
    group_sizes,
)
from finetune.dpo_test import StandIn
from finetune.sft import IGNORE

I = IGNORE


def row(pair, kind, length):
    return {"pair": pair, "kind": kind, "prompt": "x" * length}


def test_last_prompt_states_picks_the_last_prompt_token_of_each_row():
    hidden = torch.arange(2 * 7 * 3).reshape(2, 7, 3).float()
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 0, 0, 0],
        ]
    )
    labels = torch.tensor(
        [
            [I, I, I, 7, 9, I, I],
            [I, I, I, I, I, I, I],
        ]
    )
    result = last_prompt_states(hidden, attention_mask, labels)
    assert torch.equal(result[0], hidden[0, 2])
    assert torch.equal(result[1], hidden[1, 3])


def test_head_loss_is_log_two_per_row_for_a_head_with_no_opinion():
    head = torch.nn.Linear(1, 1)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    states = torch.tensor([[2.0], [-1.0], [5.0]])
    targets = torch.tensor([1.0, 0.0, 1.0])
    weights = torch.ones(3)
    assert head_loss(head, states, targets, weights).item() == pytest.approx(
        3 * math.log(2)
    )


def test_head_loss_is_lower_when_the_scores_agree_with_the_targets():
    head = torch.nn.Linear(1, 1)
    torch.nn.init.ones_(head.weight)
    torch.nn.init.zeros_(head.bias)
    states = torch.tensor([[2.0], [-1.0]])
    weights = torch.ones(2)
    agree = head_loss(head, states, torch.tensor([1.0, 0.0]), weights)
    disagree = head_loss(head, states, torch.tensor([0.0, 1.0]), weights)
    assert agree.item() == pytest.approx(0.44, abs=0.01)
    assert disagree.item() == pytest.approx(3.44, abs=0.01)


def test_head_loss_is_the_weighted_sum_of_the_row_losses():
    head = torch.nn.Linear(1, 1)
    torch.nn.init.ones_(head.weight)
    torch.nn.init.zeros_(head.bias)
    states = torch.tensor([[2.0], [-1.0]])
    targets = torch.tensor([1.0, 0.0])
    counted_three_times = head_loss(head, states, targets, torch.tensor([1.0, 3.0]))
    switched_off = head_loss(head, states, targets, torch.tensor([1.0, 0.0]))
    assert counted_three_times.item() == pytest.approx(1.07, abs=0.01)
    assert switched_off.item() == pytest.approx(0.13, abs=0.01)


def test_label_only_cuts_the_answer_and_keeps_the_prompt():
    input_ids = [11, 12, 13, 21, 22]  # prompt is 11 12 13, answer is 21 22
    input_labels = [I, I, I, 21, 22]
    ids, labels = label_only(input_ids, input_labels)
    assert ids == [11, 12, 13]
    assert labels == [I, I, I]


def test_collate_with_targets_pads_the_rows_and_returns_one_float_target_and_weight_per_row():
    batch = [
        ([11, 12, 13], [I, I, I], 1, 2.5),
        ([14, 15, 21, 22], [I, I, 21, 22], 0, 0.0),
    ]
    input_ids, attention_mask, labels, targets, weights = collate_with_targets(batch, 0)
    assert torch.equal(input_ids, torch.tensor([[11, 12, 13, 0], [14, 15, 21, 22]]))
    assert torch.equal(attention_mask, torch.tensor([[1, 1, 1, 0], [1, 1, 1, 1]]))
    assert torch.equal(labels, torch.tensor([[I, I, I, I], [I, I, 21, 22]]))
    assert targets.dtype == torch.float32
    assert torch.equal(targets, torch.tensor([1.0, 0.0]))
    assert weights.dtype == torch.float32
    assert torch.equal(weights, torch.tensor([2.5, 0.0]))


def test_collated_targets_and_weights_work_with_head_loss():
    batch = [([11, 12], [I, I], True, 1), ([13, 14], [I, I], False, 3)]
    _, _, _, targets, weights = collate_with_targets(batch, 0)
    head = torch.nn.Linear(1, 1)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    states = torch.tensor([[2.0], [-1.0]])
    assert head_loss(head, states, targets, weights).item() == pytest.approx(
        4 * math.log(2)
    )


def test_pair_weights_give_each_length_direction_half_the_total_weight():
    examples = [
        row(0, "real", 5),
        row(0, "clean", 3),
        row(1, "real", 2),
        row(1, "clean", 4),
        row(2, "real", 2),
        row(2, "clean", 4),
        row(3, "real", 2),
        row(3, "clean", 4),
    ]
    assert pair_weights(examples) == pytest.approx(
        [2.0, 2.0, 2 / 3, 2 / 3, 2 / 3, 2 / 3, 2 / 3, 2 / 3]
    )


def test_pair_weights_match_rows_by_pair_number_not_by_position():
    examples = [
        row(0, "clean", 3),
        row(1, "clean", 4),
        row(2, "clean", 4),
        row(3, "clean", 4),
        row(1, "real", 2),
        row(0, "real", 5),
        row(2, "real", 2),
        row(3, "real", 2),
    ]
    assert pair_weights(examples) == pytest.approx(
        [2.0, 2 / 3, 2 / 3, 2 / 3, 2 / 3, 2.0, 2 / 3, 2 / 3]
    )


def test_with_targets_output_contains_ids_labels_targets_and_weights():
    encoded = [([11, 12, 13], [I, I, I]), ([14, 15, 21], [I, I, 21])]
    examples = [{"kind": "real"}, {"kind": "clean"}]
    weights = [2.0, 0.5]
    assert with_targets(encoded, examples, weights) == [
        ([11, 12, 13], [I, I, I], 1.0, 2.0),
        ([14, 15, 21], [I, I, 21], 0.0, 0.5),
    ]


def test_with_targets_raises_with_lists_of_different_lengths():
    encoded = [([11, 12, 13], [I, I, I]), ([14, 15, 21], [I, I, 21])]
    examples = [{"kind": "real"}, {"kind": "clean"}]
    weights = [2.0]
    with pytest.raises(AssertionError):
        with_targets(encoded, examples, weights)


def test_group_sizes_counts_the_answer_tokens_and_adds_up_the_weights():
    batch_1 = [([11, 12, 21, 22], [I, I, 21, 22], 1.0, 0.0)]
    batch_2 = [([11, 12], [I, I], 1.0, 2.0), ([13, 14], [I, I], 0.0, 0.5)]
    assert group_sizes([batch_1, batch_2]) == (2, 2.5)


def test_group_sizes_with_no_answer_row_has_no_answer_tokens():
    batch = [([11, 12], [I, I], 1.0, 2.0), ([13, 14], [I, I], 0.0, 0.5)]
    assert group_sizes([batch]) == (0, 2.5)


def test_combine_losses_divides_each_sum_by_its_size_and_scales_the_head_part():
    assert combine_losses(6.0, 1.5, 3, 2.5, 0.5) == pytest.approx(2.3)


def test_combine_losses_with_no_answer_tokens_counts_only_the_head_part():
    assert combine_losses(6.0, 1.5, 0, 2.5, 0.5) == pytest.approx(0.3)


def test_combine_losses_with_no_weight_counts_only_the_answer_part():
    assert combine_losses(6.0, 1.5, 3, 0, 0.5) == pytest.approx(2.0)


def test_combine_losses_keeps_the_gradient_of_tensor_sums():
    answer_sum = torch.tensor(6.0, requires_grad=True)
    head_sum = torch.tensor(1.5, requires_grad=True)
    combine_losses(answer_sum, head_sum, 3, 2.5, 0.5).backward()
    assert answer_sum.grad.item() == pytest.approx(1 / 3)
    assert head_sum.grad.item() == pytest.approx(0.2)


def test_split_by_repo_holds_back_the_named_repositories_and_keeps_the_order():
    examples = [
        {"repo": "a", "pair": 0},
        {"repo": "a", "pair": 0},
        {"repo": "b", "pair": 1},
        {"repo": "c", "pair": 2},
        {"repo": "b", "pair": 1},
    ]
    kept, held = split_by_repo(examples, {"b"})
    assert kept == [{"repo": "a", "pair": 0}, {"repo": "a", "pair": 0}, {"repo": "c", "pair": 2}]
    assert held == [{"repo": "b", "pair": 1}, {"repo": "b", "pair": 1}]


def test_split_by_repo_loses_nothing_and_shares_no_repository():
    examples = [
        {"repo": "a", "pair": 0},
        {"repo": "a", "pair": 0},
        {"repo": "b", "pair": 1},
        {"repo": "c", "pair": 2},
        {"repo": "b", "pair": 1},
    ]
    kept, held = split_by_repo(examples, {"a", "c"})
    assert len(kept) + len(held) == len(examples)
    assert {example["repo"] for example in kept} & {example["repo"] for example in held} == set()


def evaluation_rows():
    return [
        ([1, 2, 3, 4], [I, I, 3, 4], 1.0, 0.0),
        ([1, 2, 3], [I, I, I], 1.0, 2.0),
        ([4, 5], [I, I], 0.0, 0.5),
    ]


def test_evaluate_gives_log_two_for_a_head_with_no_opinion():
    torch.manual_seed(0)
    stand_in = StandIn()
    head = torch.nn.Linear(4, 1)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    batches = [[row] for row in evaluation_rows()]
    _, head_mean = evaluate(stand_in, head, batches, 0, "cpu")
    assert head_mean == pytest.approx(math.log(2))


def test_evaluate_does_not_depend_on_how_the_rows_are_batched():
    torch.manual_seed(0)
    stand_in = StandIn()
    head = torch.nn.Linear(4, 1)
    apart = evaluate(stand_in, head, [[row] for row in evaluation_rows()], 0, "cpu")
    together = evaluate(stand_in, head, [evaluation_rows()], 0, "cpu")
    assert apart[0] == pytest.approx(together[0], abs=1e-5)
    assert apart[1] == pytest.approx(together[1], abs=1e-5)
    assert apart[0] > 0


class StandInTokeniser:
    eos_token_id = 9

    def apply_chat_template(self, messages, **kwargs):
        return [1, 2, 3]

    def __call__(self, text, add_special_tokens):
        return SimpleNamespace(input_ids=[5] * len(text))


def example(pair, kind, length):
    return {"system": "s", "prompt": "x" * length, "answer": "ab", "kind": kind, "pair": pair}


def test_answer_rows_keep_their_answer_and_have_weight_zero():
    rows = answer_rows([example(0, "real", 4)], StandInTokeniser())
    assert rows == [([1, 2, 3, 5, 5, 9], [I, I, I, 5, 5, 9], 1.0, 0.0)]


def test_pair_rows_have_no_answer_tokens_and_carry_the_pair_weights():
    examples = [
        example(0, "real", 5),
        example(0, "clean", 3),
        example(1, "real", 2),
        example(1, "clean", 4),
        example(2, "real", 2),
        example(2, "clean", 4),
    ]
    rows = pair_rows(examples, StandInTokeniser())
    assert [ids for ids, _, _, _ in rows] == [[1, 2, 3]] * 6
    assert [labels for _, labels, _, _ in rows] == [[I, I, I]] * 6
    assert [target for _, _, target, _ in rows] == [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    assert [weight for _, _, _, weight in rows] == pytest.approx([1.5, 1.5, 0.75, 0.75, 0.75, 0.75])
