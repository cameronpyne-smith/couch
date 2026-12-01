from reinforcement_learning.corridor import step


def test_a_step_right_moves_one_square_and_costs_one():
    assert step(0, 1, 5) == (1, -1, False)


def test_a_step_left_moves_one_square_back():
    assert step(2, 0, 5) == (1, -1, False)


def test_the_wall_stops_a_step_left_from_the_first_square():
    assert step(0, 0, 5) == (0, -1, False)


def test_reaching_the_last_square_ends_the_episode():
    assert step(3, 1, 5) == (4, -1, True)
    assert step(0, 1, 2) == (1, -1, True)
