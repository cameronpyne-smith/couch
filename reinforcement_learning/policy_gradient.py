import random

import torch

from reinforcement_learning.corridor import play, rewards_to_go


def autograd_update(logits, arm, reward, learning_rate, baseline=0.0):
    scores = torch.tensor(logits, dtype=torch.float64, requires_grad=True)
    log_probabilities = torch.log_softmax(scores, dim=0)
    loss = -(reward - baseline) * log_probabilities[arm]
    loss.backward()
    return (scores - learning_rate * scores.grad).detach().tolist()

def episode_loss(scores, moves):
    log_probabilities = torch.log_softmax(scores, dim=1)
    rewards = [reward for _, _, reward in moves]
    credits = rewards_to_go(rewards)
    loss = 0
    for (position, action, _), credit in zip(moves, credits):
        loss = loss -credit * log_probabilities[position, action]
    return loss

def learn(length, episodes, learning_rate, seed, limit):
    rng = random.Random(seed)
    scores = torch.zeros(length, 2, dtype=torch.float64, requires_grad=True)
    lengths = []
    for _ in range(episodes):
        moves = play(scores.tolist(), length, rng, limit)
        loss = episode_loss(scores, moves)
        loss.backward()
        with torch.no_grad():
            scores -= learning_rate * scores.grad
        scores.grad.zero_()
        lengths.append(len(moves))
    return scores, lengths
