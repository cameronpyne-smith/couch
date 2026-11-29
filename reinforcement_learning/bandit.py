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

def update(logits, arm, reward, learning_rate, baseline=0.0):
    probabilities = softmax(logits)

    return [
        logit + learning_rate * (reward - baseline) * ((1 if i == arm else 0) - probabilities[i])
        for i, logit in enumerate(logits)
    ]

def train(rates, pulls, learning_rate, seed, use_baseline=False):
    rng = random.Random(seed)
    logits = [0.0] * len(rates)
    baseline = 0.0
    for i in range(pulls):
        probabilities = softmax(logits)
        choice = choose(probabilities, rng)
        reward = pull(rates, choice, rng)
        logits = update(logits, choice, reward, learning_rate, baseline)
        if use_baseline:
            baseline += (reward - baseline) / (i + 1)
    return softmax(logits)

def success_rate(rates, pulls, learning_rate, seeds, use_baseline):
    best = rates.index(max(rates))
    successes = 0
    for seed in range(seeds):
        probabilities = train(rates, pulls, learning_rate, seed, use_baseline)
        if probabilities.index(max(probabilities)) == best:
            successes += 1
    return successes / seeds

if __name__ == "__main__":
    print(train([0.2, 0.5, 0.8], 2000, 0.1, seed=0))
    print(success_rate([0.4, 0.5, 0.6], 500, 0.5, 200, use_baseline=False))
    print(success_rate([0.4, 0.5, 0.6], 500, 0.5, 200, use_baseline=True))
