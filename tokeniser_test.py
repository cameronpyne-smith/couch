import pytest

from tokeniser import BytePairTokeniser, Tokeniser, merge, merged_word, merges_from, pair_counts, train_merges, word_counts

TEXT = "hello"


@pytest.fixture
def tokeniser():
    return Tokeniser(TEXT)


def test_decode_is_the_inverse_of_encode(tokeniser):
    assert tokeniser.decode(tokeniser.encode(TEXT)) == TEXT


def test_vocab_size_is_number_of_distinct_characters(tokeniser):
    assert tokeniser.vocab_size == 4


def test_ids_follow_sorted_character_order(tokeniser):
    assert tokeniser.encode(TEXT) == [1, 0, 2, 2, 3]


def test_unknown_character_raises(tokeniser):
    with pytest.raises(KeyError):
        tokeniser.encode("x")


def test_each_distinct_word_is_counted_as_characters_with_a_leading_space():
    assert word_counts(["pay sam", "pay tax"]) == {(" ", "p", "a", "y"): 2, (" ", "s", "a", "m"): 1, (" ", "t", "a", "x"): 1}


def test_any_run_of_whitespace_separates_words():
    assert word_counts(["  pay   sam "]) == {(" ", "p", "a", "y"): 1, (" ", "s", "a", "m"): 1}


def test_a_pair_is_counted_once_for_every_occurrence_of_its_word():
    pairs = pair_counts({(" ", "p", "a", "y"): 2, (" ", "t", "a", "x"): 1})
    assert pairs == {(" ", "p"): 2, ("p", "a"): 2, ("a", "y"): 2, (" ", "t"): 1, ("t", "a"): 1, ("a", "x"): 1}


def test_a_pair_shared_by_two_words_adds_their_counts():
    assert pair_counts({(" ", "p", "a"): 2, (" ", "p", "i"): 3})[(" ", "p")] == 5


def test_no_pair_spans_two_words():
    pairs = pair_counts(word_counts(["pay sam", "pay tax"]))
    assert all(right != " " for _, right in pairs)


def test_a_pair_is_joined_only_where_left_is_directly_followed_by_right():
    assert merged_word((" ", "p", "a", "y"), ("p", "a")) == (" ", "pa", "y")
    assert merged_word((" ", "s", "a", "m"), ("p", "a")) == (" ", "s", "a", "m")
    assert merged_word((" ", "a", "p", "e"), ("p", "a")) == (" ", "a", "p", "e")


def test_a_joined_token_is_not_reused_for_the_next_join():
    assert merged_word((" ", "a", "a", "a"), ("a", "a")) == (" ", "aa", "a")


def test_a_pair_at_the_end_of_a_word_is_joined():
    assert merged_word((" ", "t", "a", "p", "a"), ("p", "a")) == (" ", "t", "a", "pa")


def test_merge_rewrites_every_word_and_keeps_its_count():
    words = {(" ", "p", "a", "y"): 2, (" ", "s", "a", "m"): 1}
    assert merge(words, ("p", "a")) == {(" ", "pa", "y"): 2, (" ", "s", "a", "m"): 1}


def test_words_that_become_the_same_add_their_counts():
    assert merge({("a", "b"): 2, ("ab",): 3}, ("a", "b")) == {("ab",): 5}


SENTENCES = ["pay sam on friday", "pay tax by friday", "pay the vet friday", "call sam"]


def replayed(word, merges):
    tokens = tuple(" " + word)
    for pair in merges:
        tokens = merged_word(tokens, pair)
    return tokens


def test_the_first_merge_is_the_most_frequent_pair():
    assert train_merges(["aab aab aac", "xy"], 1) == [("a", "a")]


def test_a_later_merge_can_build_on_an_earlier_one():
    assert train_merges(["aab aab aac"], 2) == [("a", "a"), (" ", "aa")]


def test_training_stops_at_the_requested_number_of_merges():
    assert len(train_merges(SENTENCES, 5)) == 5


def test_training_stops_early_when_every_word_is_one_token():
    assert len(train_merges(["ab ab"], 100)) == 2


def test_a_frequent_word_becomes_one_token_and_a_rare_one_stays_in_pieces():
    tokeniser = BytePairTokeniser(SENTENCES, 8)
    assert len(tokeniser.encode("friday")) == 1
    assert len(tokeniser.encode("vet")) > 1


def test_encoding_matches_replaying_the_merges_in_order():
    tokeniser = BytePairTokeniser(SENTENCES, 12)
    for word in ("friday", "payday", "samba", "x", "the", "fry"):
        assert tokeniser.pieces(word) == replayed(word, tokeniser.merges)


def test_byte_pair_decode_is_the_inverse_of_encode():
    tokeniser = BytePairTokeniser(SENTENCES, 12)
    assert tokeniser.decode(tokeniser.encode("call the vet friday")) == "call the vet friday"


def test_an_unseen_word_is_built_from_known_pieces():
    tokeniser = BytePairTokeniser(SENTENCES, 12)
    assert tokeniser.decode(tokeniser.encode("payday")) == "payday"
    assert BytePairTokeniser.UNKNOWN not in tokeniser.encode("payday")


def test_an_unseen_character_becomes_the_unknown_token():
    tokeniser = BytePairTokeniser(SENTENCES, 12)
    assert tokeniser.encode("z") == [tokeniser.token_to_id_map[" "], BytePairTokeniser.UNKNOWN]


def test_vocabulary_is_two_special_tokens_plus_characters_plus_merges():
    tokeniser = BytePairTokeniser(["ab ab"], 100)
    assert tokeniser.tokens == ["<pad>", "<unknown>", " ", "a", "b", "ab", " ab"]


def test_a_tokeniser_rebuilt_from_its_parts_encodes_the_same():
    tokeniser = BytePairTokeniser(SENTENCES, 12)
    rebuilt = BytePairTokeniser.from_parts([list(pair) for pair in tokeniser.merges], tokeniser.tokens)
    assert rebuilt.encode("pay the vet payday") == tokeniser.encode("pay the vet payday")
    assert rebuilt.vocab_size == tokeniser.vocab_size


def test_a_tokeniser_built_from_word_counts_matches_one_built_from_the_sentences():
    built = BytePairTokeniser.from_word_counts(word_counts(SENTENCES), 12)
    assert built.merges == BytePairTokeniser(SENTENCES, 12).merges
    assert built.tokens == BytePairTokeniser(SENTENCES, 12).tokens


def test_a_word_counted_many_times_decides_the_first_merge():
    assert merges_from({(" ", "x", "y"): 5, (" ", "a", "b"): 1, (" ", "a", "c"): 1}, 1) == [("x", "y")]
