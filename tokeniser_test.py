import pytest

from tokeniser import Tokeniser, pair_counts, word_counts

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
