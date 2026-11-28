import random
import math


def softmax(logits: list[float]) -> list[float]:
    exponentials = [math.exp(logit) for logit in logits]
    total = sum(exponentials)
    return [exponential / total for exponential in exponentials]

def pull(rates, arm, rng) -> int:
    return int(rates[arm] > rng.random())

def choose(probabilities, rng):
    return rng.choices(range(len(probabilities)), weights=probabilities)[0]

def update(logits, arm, reward, learning_rate):
    probabilities = softmax(logits)
    return [
        logit + learning_rate * reward * ((1 if i == arm else 0) - probabilities[i])
        for i, logit in enumerate(logits)
    ]

def train(rates, pulls, learning_rate, seed):
    rng = random.Random(seed)
    logits = [0.0] * len(rates)
    for _ in range(pulls):
        probabilities = softmax(logits)
        choice = choose(probabilities, rng)
        reward = pull(rates, choice, rng)
        logits = update(logits, choice, reward, learning_rate)
    return softmax(logits)

if __name__ == "__main__":
    print(train([0.2, 0.5, 0.8], 2000, 0.1, seed=0))
