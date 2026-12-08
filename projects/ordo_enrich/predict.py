from collections import Counter

from projects.ordo_enrich.compose import NOTHING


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
