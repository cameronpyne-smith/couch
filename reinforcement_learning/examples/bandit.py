import random
import statistics

import torch

from reinforcement_learning.policy_gradient import choose, softmax


def pull(rates, arm, rng) -> int:
    return int(rates[arm] > rng.random())

def update(logits, arm, reward, learning_rate, baseline=0.0):
    probabilities = softmax(logits)

    return [
        logit + learning_rate * (reward - baseline) * ((1 if i == arm else 0) - probabilities[i])
        for i, logit in enumerate(logits)
    ]

def autograd_update(logits, arm, reward, learning_rate, baseline=0.0):
    scores = torch.tensor(logits, dtype=torch.float64, requires_grad=True)
    log_probabilities = torch.log_softmax(scores, dim=0)
    loss = -(reward - baseline) * log_probabilities[arm]
    loss.backward()
    return (scores - learning_rate * scores.grad).detach().tolist()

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

def update_spread(rates, logits, learning_rate, baseline, samples, seed):
    rng = random.Random(seed)
    probabilities = softmax(logits)
    changes = []
    for _ in range(samples):
        choice = choose(probabilities, rng)
        reward = pull(rates, choice, rng)
        updated = update(logits, choice, reward, learning_rate, baseline)
        changes.append([new - old for new, old in zip(updated, logits)])
    per_arm = list(zip(*changes))
    return [statistics.mean(arm) for arm in per_arm], [statistics.pvariance(arm) for arm in per_arm]

if __name__ == "__main__":
    print(train([0.2, 0.5, 0.8], 2000, 0.1, seed=0))
    print(success_rate([0.4, 0.5, 0.6], 500, 0.5, 200, use_baseline=False))
    print(success_rate([0.4, 0.5, 0.6], 500, 0.5, 200, use_baseline=True))
    print(update_spread([0.4, 0.5, 0.6], [0.0, 0.0, 0.0], 0.5, 0.0, 100000, seed=0))
    print(update_spread([0.4, 0.5, 0.6], [0.0, 0.0, 0.0], 0.5, 0.5, 100000, seed=0))
