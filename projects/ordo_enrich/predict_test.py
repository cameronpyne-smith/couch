from projects.ordo_enrich.predict import same_dates, voted_tags


def test_one_stray_token_is_outvoted_by_the_rest_of_its_word():
    token_tags = ["O", "O", "O", "due", "O", "due", "due"]
    assert voted_tags(token_tags, [1, 4, 1, 1]) == ["O", "O", "due", "due"]


def test_a_tie_with_nothing_keeps_the_word():
    assert voted_tags(["O", "due"], [2]) == ["O"]


def test_a_tie_between_two_date_tags_keeps_the_word():
    assert voted_tags(["due", "recur"], [2]) == ["O"]


def test_a_tie_for_first_place_among_three_tags_keeps_the_word():
    assert voted_tags(["due", "due", "recur", "recur", "start"], [5]) == ["O"]


def test_a_majority_wins_against_nothing():
    assert voted_tags(["due", "due", "O"], [3]) == ["due"]


def test_a_single_token_word_takes_its_token():
    assert voted_tags(["recur", "O"], [1, 1]) == ["recur", "O"]


def test_each_word_votes_only_with_its_own_tokens():
    assert voted_tags(["due", "due", "O", "O", "O"], [2, 3]) == ["due", "O"]


WORDS = ["Book", "flights", "for", "Friday"]


def test_a_missed_linking_word_still_gives_the_same_date():
    assert same_dates(WORDS, ["O", "O", "due", "due"], ["O", "O", "O", "due"])


def test_an_extra_linking_word_still_gives_the_same_date():
    assert same_dates(["Pay", "Sam", "on", "the", "3rd,"], ["O", "O", "O", "O", "due"], ["O", "O", "due", "due", "due"])


def test_a_missed_date_word_is_a_different_date():
    assert not same_dates(WORDS, ["O", "O", "due", "due"], ["O", "O", "due", "O"])


def test_a_marked_task_word_is_a_different_date():
    assert not same_dates(WORDS, ["O", "O", "due", "due"], ["O", "due", "due", "due"])


def test_the_wrong_kind_of_tag_is_a_different_date():
    assert not same_dates(WORDS, ["O", "O", "due", "due"], ["O", "O", "start", "start"])


def test_words_that_change_the_meaning_are_not_linking_words():
    assert not same_dates(["Mow", "every", "Friday"], ["O", "recur", "recur"], ["O", "O", "recur"])
    assert not same_dates(["Book", "3", "weeks", "after", "the", "last"], ["O", "recur", "recur", "recur", "recur", "recur"], ["O", "recur", "recur", "O", "recur", "recur"])
