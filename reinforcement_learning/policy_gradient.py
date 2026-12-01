import math

import torch


def softmax(logits: list[float]) -> list[float]:
    exponentials = [math.exp(logit) for logit in logits]
    total = sum(exponentials)
    return [exponential / total for exponential in exponentials]

def choose(probabilities, rng):
    return rng.choices(range(len(probabilities)), weights=probabilities)[0]

def rewards_to_go(rewards):
    totals = []
    for i in range(len(rewards)):
        totals.append(sum(rewards[i:]))
    return totals

def episode_loss(scores, moves, baselines=None):
    if baselines is None:
        baselines = [0.0] * len(scores)
    log_probabilities = torch.log_softmax(scores, dim=1)
    rewards = [reward for _, _, reward in moves]
    credits = rewards_to_go(rewards)
    loss = 0
    for (position, action, _), credit in zip(moves, credits):
        loss = loss - (credit - baselines[position]) * log_probabilities[position, action]
    return loss
