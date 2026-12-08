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


def merged_word(word, pair):
    left, right = pair
    new = []
    j = 0
    while j < len(word):
        if j + 1 < len(word) and word[j] == left and word[j + 1] == right:
            new.append(left + right)
            j += 2
        else:
            new.append(word[j])
            j += 1
    return tuple(new)


def merge(words, pair):
    table = Counter()
    for word, count in words.items():
        table[merged_word(word, pair)] += count
    return table

def merges_from(words, count):
    merges = []
    for _ in range(count):
        pairs = pair_counts(words)
        if not pairs:
            break
        best = max(pairs, key=lambda pair: (pairs[pair], pair))
        words = merge(words, best)
        merges.append(best)
    return merges


def train_merges(sentences, count):
    return merges_from(word_counts(sentences), count)


def vocabulary(merges, characters):
    return merges, ["<pad>", "<unknown>"] + characters + [left + right for left, right in merges]


class BytePairTokeniser:
    PAD = 0
    UNKNOWN = 1

    def __init__(self, sentences, merge_count):
        characters = sorted(set(" " + "".join(sentences)) - set("\t\n\r"))
        self.load(*vocabulary(train_merges(sentences, merge_count), characters))

    @classmethod
    def from_parts(cls, merges, tokens):
        tokeniser = cls.__new__(cls)
        tokeniser.load(merges, tokens)
        return tokeniser

    @classmethod
    def from_word_counts(cls, words, merge_count):
        characters = sorted({character for word in words for character in word})
        return cls.from_parts(*vocabulary(merges_from(words, merge_count), characters))

    def load(self, merges, tokens):
        self.merges = [tuple(pair) for pair in merges]
        self.ranks = {pair: rank for rank, pair in enumerate(self.merges)}
        self.tokens = list(tokens)
        self.token_to_id_map = {token: i for i, token in enumerate(self.tokens)}
        self.vocab_size = len(self.tokens)
        self.cache = {}

    def pieces(self, word):
        tokens = tuple(" " + word)
        while len(tokens) > 1:
            best = min(zip(tokens, tokens[1:]), key=lambda pair: self.ranks.get(pair, len(self.ranks)))
            if best not in self.ranks:
                break
            tokens = merged_word(tokens, best)
        return tokens

    def encode_word(self, word: str) -> list[int]:
        if word not in self.cache:
            self.cache[word] = [self.token_to_id_map.get(token, self.UNKNOWN) for token in self.pieces(word)]
        return self.cache[word]

    def encode(self, text: str) -> list[int]:
        return [i for word in text.split() for i in self.encode_word(word)]

    def decode(self, numbers: list[int]) -> str:
        return "".join(self.tokens[i] for i in numbers).removeprefix(" ")
