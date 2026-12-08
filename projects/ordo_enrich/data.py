import torch

from projects.ordo_enrich.compose import DUE, NOTHING, RECUR, START
from projects.ordo_enrich.loss import IGNORE
from tokeniser import BytePairTokeniser

TAGS = [NOTHING, DUE, START, RECUR]
CLASSES = {
    "difficulty": ["low", "medium", "high"],
    "priority": ["low", "normal", "high"],
    "minutes": [0, 10, 30, 60, 120, 240],
    "recur_kind": ["", "every", "after"],
}
MINUTE_LIMITS = [0, 15, 45, 90, 180]


def token_tags(words, tags, tokeniser):
    ids, tag_ids = [], []
    for word, tag in zip(words, tags):
        word_ids = tokeniser.encode_word(word)
        ids.extend(word_ids)
        tag_ids.extend([TAGS.index(tag)] * len(word_ids))
    return ids, tag_ids


def minutes_bucket(minutes):
    return sum(minutes > limit for limit in MINUTE_LIMITS)


def class_ids(row):
    known = {name: row[name] for name in CLASSES if row.get(name) is not None}
    return {name: minutes_bucket(value) if name == "minutes" else CLASSES[name].index(value) for name, value in known.items()}


def encode_example(row, tokeniser):
    ids, tag_ids = token_tags(row["words"], row["tags"], tokeniser)
    return {"ids": ids, "tags": tag_ids, "classes": class_ids(row)}


def batch(examples):
    longest = max(len(example["ids"]) for example in examples)
    gaps = [longest - len(example["ids"]) for example in examples]
    return {
        "ids": torch.tensor([example["ids"] + [BytePairTokeniser.PAD] * gap for example, gap in zip(examples, gaps)]),
        "keep": torch.tensor([[True] * len(example["ids"]) + [False] * gap for example, gap in zip(examples, gaps)]),
        "tags": torch.tensor([example["tags"] + [IGNORE] * gap for example, gap in zip(examples, gaps)]),
        "classes": {name: torch.tensor([example["classes"].get(name, IGNORE) for example in examples]) for name in CLASSES},
    }


def hide_tokens(ids, keep, rate):
    hidden = (torch.rand(ids.shape, device=ids.device) < rate) & keep
    return ids.masked_fill(hidden, BytePairTokeniser.UNKNOWN)


def hidden_inputs(ids, keep, rate, vocab_size, generator=None):
    chosen = (torch.rand(ids.shape, generator=generator, device=ids.device) < rate) & keep
    how = torch.rand(ids.shape, generator=generator, device=ids.device)
    other = torch.randint(2, vocab_size, ids.shape, generator=generator, device=ids.device)
    inputs = ids.masked_fill(chosen & (how < 0.8), BytePairTokeniser.UNKNOWN)
    inputs = torch.where(chosen & (how >= 0.9), other, inputs)
    return inputs, ids.masked_fill(~chosen, IGNORE)
