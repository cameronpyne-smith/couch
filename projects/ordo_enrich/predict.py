from collections import Counter

import torch

from projects.ordo_enrich.compose import NOTHING
from projects.ordo_enrich.data import TAGS, batch, encode_example
from projects.ordo_enrich.loss import IGNORE, masked_cross_entropy

LINKING = {"by", "on", "for", "at", "in", "before", "due", "from", "starting", "until", "the", "of"}


def same_dates(words, tags, guessed):
    return all(tag == guess for word, tag, guess in zip(words, tags, guessed) if word.lower().strip(".,:;!?-") not in LINKING)


def winner(votes):
    ranked = Counter(votes).most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return NOTHING
    return ranked[0][0]


def voted_tags(token_tags, word_lengths):
    words = []
    start = 0
    for length in word_lengths:
        words.append(winner(token_tags[start : start + length]))
        start += length
    return words


def on_device(made, device):
    return {**{name: made[name].to(device) for name in ("ids", "keep", "tags")}, "classes": {name: ids.to(device) for name, ids in made["classes"].items()}}


def evaluate(model, tokeniser, rows, batch_size=256):
    device = next(model.parameters()).device
    totals = Counter()
    model.eval()
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            made = on_device(batch([encode_example(row, tokeniser) for row in chunk]), device)
            tag_logits, class_logits = model(made["ids"], made["keep"])
            tokens = made["keep"].sum().item()
            totals["tag_loss"] += masked_cross_entropy(tag_logits, made["tags"]).item() * tokens
            totals["tokens"] += tokens
            for row, picked in zip(chunk, tag_logits.argmax(dim=-1).tolist()):
                lengths = [len(tokeniser.encode_word(word)) for word in row["words"]]
                voted = voted_tags([TAGS[i] for i in picked[: sum(lengths)]], lengths)
                totals["words_right"] += sum(guess == tag for guess, tag in zip(voted, row["tags"]))
                totals["words"] += len(voted)
                totals["sentences_right"] += voted == row["tags"]
                totals["dates_right"] += same_dates(row["words"], row["tags"], voted)
            for name, logits in class_logits.items():
                counted = made["classes"][name] != IGNORE
                totals[name + "_right"] += ((logits.argmax(dim=-1) == made["classes"][name]) & counted).sum().item()
                totals[name] += counted.sum().item()
    model.train()
    scores = {"tag_loss": totals["tag_loss"] / totals["tokens"], "sentences": totals["sentences_right"] / len(rows), "dates": totals["dates_right"] / len(rows), "words": totals["words_right"] / totals["words"]}
    scores.update({name: totals[name + "_right"] / totals[name] for name in class_logits if totals[name]})
    return scores
