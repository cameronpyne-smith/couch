from collections import Counter


class Tokeniser:
    def __init__(self, text):
        self.chars = sorted(set(text))
        self.vocab_size = len(self.chars)
        self.char_to_id_map = {c: i for i, c in enumerate(self.chars)}

    def encode(self, text: str) -> list[int]:
        return [self.char_to_id_map[c] for c in text]

    def decode(self, numbers: list[int]) -> str:
        return "".join(self.chars[i] for i in numbers)


def word_counts(sentences: list[str]):
    table = Counter()
    for sentence in sentences:
        words = sentence.split()
        for word in words:
            word_token = " " + word
            table[tuple(word_token)] += 1
    return table

def pair_counts(words):
    table = Counter()
    for word, count in words.items():
        for pair in zip(word, word[1:]):
            table[pair] += count
    return table
