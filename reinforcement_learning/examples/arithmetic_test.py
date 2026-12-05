import random

from reinforcement_learning.examples.arithmetic import last_number, make_problem, reward


def test_a_problem_has_the_asked_number_of_digits_and_the_right_answer():
    problem = make_problem(random.Random(0), (3, 2))
    left, right = [int(n) for n in problem["question"].split("?")[0].removeprefix("What is ").split(" * ")]
    assert 100 <= left <= 999
    assert 10 <= right <= 99
    assert problem["answer"] == left * right


def test_the_same_seed_gives_the_same_problems():
    assert make_problem(random.Random(3), (2, 2)) == make_problem(random.Random(3), (2, 2))


def test_the_last_number_in_the_text_is_the_answer_read():
    assert last_number("12 * 34 = 408") == 408
    assert last_number("The answer is 28,454.") == 28454
    assert last_number("-15") == -15
    assert last_number("I am not sure") is None


def test_the_reward_is_one_only_for_the_right_number():
    assert reward("28454", 28454) == 1.0
    assert reward("347 * 82 = 28,454", 28454) == 1.0
    assert reward("28444", 28454) == 0.0
    assert reward("no idea", 28454) == 0.0
