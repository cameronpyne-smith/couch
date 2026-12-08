from model import log_probs

IGNORE = -1
WEIGHTS = {"tags": 1.0, "recur_kind": 0.5, "difficulty": 0.2, "priority": 0.2, "minutes": 0.2}


def masked_cross_entropy(logits, targets):
    counted = targets != IGNORE
    chosen = log_probs(logits).gather(dim=-1, index=targets.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return -(chosen * counted).sum() / counted.sum().clamp(min=1)


def total_loss(tag_logits, class_logits, tags, classes, weights):
    parts = {"tags": masked_cross_entropy(tag_logits, tags)}
    for name, logits in class_logits.items():
        parts[name] = masked_cross_entropy(logits, classes[name])
    return sum(weights[name] * part for name, part in parts.items()), parts
