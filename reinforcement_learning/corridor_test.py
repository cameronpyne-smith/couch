import random

from reinforcement_learning.corridor import play, rewards_to_go, step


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


def test_each_move_is_credited_with_its_own_reward_and_those_after_it():
    assert rewards_to_go([1, 0, 2]) == [3, 2, 2]
    assert rewards_to_go([-1, -1, -1, -1]) == [-4, -3, -2, -1]
    assert rewards_to_go([]) == []
