from projects.ordo_enrich.predict import voted_tags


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
