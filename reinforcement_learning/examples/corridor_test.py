import random

from reinforcement_learning.examples.corridor import learn, play, step


def test_a_step_right_moves_one_square_and_costs_one():
    assert step(0, 1, 5) == (1, -1, False)


def test_a_step_left_moves_one_square_back():
    assert step(2, 0, 5) == (1, -1, False)


def test_the_wall_stops_a_step_left_from_the_first_square():
    assert step(0, 0, 5) == (0, -1, False)


def test_reaching_the_last_square_ends_the_episode():
    assert step(3, 1, 5) == (4, -1, True)
    assert step(0, 1, 2) == (1, -1, True)


def test_a_player_that_always_goes_right_takes_the_shortest_path():
    moves = play([[-9.0, 9.0]] * 5, 5, random.Random(0), 50)
    assert moves == [(0, 1, -1), (1, 1, -1), (2, 1, -1), (3, 1, -1)]


def test_an_episode_stops_at_the_limit():
    moves = play([[0.0, 0.0]] * 5, 5, random.Random(0), 3)
    assert len(moves) == 3


def test_learning_brings_games_close_to_the_shortest_path():
    scores, lengths = learn(5, 300, 0.01, seed=0, limit=50)
    assert sum(lengths[-20:]) / 20 < 5
    assert sum(lengths[-20:]) < sum(lengths[:20])
    for square in range(4):
        assert scores[square, 1] > scores[square, 0]


def test_a_baseline_rescues_a_run_that_gets_stuck_without_one():
    _, plain = learn(5, 300, 0.05, seed=0, limit=50)
    _, with_baseline = learn(5, 300, 0.05, seed=0, limit=50, use_baseline=True)
    assert sum(plain[-50:]) / 50 == 50
    assert sum(with_baseline[-50:]) / 50 < 5
