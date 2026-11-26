import torch
import torch.nn.functional as F

from finetune.sft import IGNORE, answer_loss, collate, encode, hidden_states


def last_prompt_states(hidden, attention_mask, labels):
    mask = (labels == IGNORE) & (attention_mask == 1)
    count = mask.sum(dim=1)
    positions = count - 1
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    return hidden[rows, positions]


def head_loss(head, states, targets, weights):
    scores = head(states.float()).squeeze(-1)
    return F.binary_cross_entropy_with_logits(
        scores, targets, weight=weights, reduction="sum"
    )


def label_only(ids, labels):
    prompt_length = labels.count(IGNORE)
    return ids[:prompt_length], labels[:prompt_length]


def collate_with_targets(batch, pad_id):
    rows = [(ids, labels) for ids, labels, _, _ in batch]
    input_ids, attention_mask, labels = collate(rows, pad_id)
    targets = torch.tensor([target for _, _, target, _ in batch], dtype=torch.float32)
    weights = torch.tensor([weight for _, _, _, weight in batch], dtype=torch.float32)
    return input_ids, attention_mask, labels, targets, weights


def pair_weights(examples):
    buggy = {
        example["pair"]: len(example["prompt"])
        for example in examples
        if example["kind"] == "real"
    }
    fixed = {
        example["pair"]: len(example["prompt"])
        for example in examples
        if example["kind"] != "real"
    }
    longer = {pair: buggy[pair] >= fixed[pair] for pair in buggy}
    longer_count = sum(longer.values())
    shorter_count = len(longer) - longer_count
    weight = {
        True: len(longer) / (2 * longer_count),
        False: len(longer) / (2 * shorter_count),
    }
    return [weight[longer[example["pair"]]] for example in examples]


def with_targets(encoded, examples, weights):
    assert len(encoded) == len(examples) == len(weights)
    rows = []
    for (ids, labels), example, weight in zip(encoded, examples, weights):
        rows.append((ids, labels, float(example["kind"] == "real"), weight))
    return rows

def group_sizes(group):
    answer_tokens = sum(label != IGNORE for batch in group for _, labels, _, _ in batch for label in labels)
    weights = sum(weight for batch in group for _, _, _, weight in batch)
    return answer_tokens, weights

def combine_losses(answer_sum, head_sum, answer_tokens, weight_total, head_weight):
    total = 0.0
    if answer_tokens != 0:
        total += answer_sum / answer_tokens
    if weight_total != 0:
        total += head_weight * head_sum / weight_total
    return total


def split_by_repo(examples, repos):
    kept = [example for example in examples if example["repo"] not in repos]
    held = [example for example in examples if example["repo"] in repos]
    return kept, held


def evaluate(model, head, batches, pad_id, device):
    answer_tokens, weight_total = group_sizes(batches)
    answer_sum = 0.0
    head_sum = 0.0
    model.eval()
    with torch.no_grad():
        for batch in batches:
            input_ids, attention_mask, labels, targets, weights = tuple(tensor.to(device) for tensor in collate_with_targets(batch, pad_id))
            hidden = hidden_states(model, input_ids, attention_mask)
            answer_sum += answer_loss(model, hidden, labels).item()
            states = last_prompt_states(hidden, attention_mask, labels)
            head_sum += head_loss(head, states, targets, weights).item()
    model.train()
    return answer_sum / max(answer_tokens, 1), head_sum / max(weight_total, 1)


def answer_rows(examples, tokeniser):
    encoded = [encode(example, tokeniser) for example in examples]
    return with_targets(encoded, examples, [0.0] * len(examples))


def pair_rows(examples, tokeniser):
    encoded = [label_only(*encode(example, tokeniser)) for example in examples]
    return with_targets(encoded, examples, pair_weights(examples))
