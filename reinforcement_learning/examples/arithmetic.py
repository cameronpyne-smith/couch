import re


def make_problem(rng, digits):
    left = rng.randrange(10 ** (digits[0] - 1), 10 ** digits[0])
    right = rng.randrange(10 ** (digits[1] - 1), 10 ** digits[1])
    return {"question": f"What is {left} * {right}? Reply with only the number.", "answer": left * right}


def last_number(text):
    numbers = re.findall(r"-?\d[\d,]*", text)
    return int(numbers[-1].replace(",", "").rstrip("-") or 0) if numbers else None


def reward(text, answer):
    return 1.0 if last_number(text) == answer else 0.0
