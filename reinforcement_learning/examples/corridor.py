import random

import torch

from reinforcement_learning.policy_gradient import choose, episode_loss, rewards_to_go, softmax


def step(position, action, length):
    new_position = max(0, position + (-1 if action == 0 else 1))
    reward = -1
    done = new_position == length - 1
    return new_position, reward, done

def play(logits, length, rng, limit):
    position = 0
    moves = []
    for _ in range(limit):
        probabilities = softmax(logits[position])
        action = choose(probabilities, rng)
        new_position, reward, done = step(position, action, length)
        moves.append((position, action, reward))
        position = new_position
        if done:
            break
    return moves

def learn(length, episodes, learning_rate, seed, limit, use_baseline=False):
    rng = random.Random(seed)
    scores = torch.zeros(length, 2, dtype=torch.float64, requires_grad=True)
    lengths = []
    baselines = [0.0] * length if use_baseline else None
    counts = [0] * length
    for _ in range(episodes):
        moves = play(scores.tolist(), length, rng, limit)
        loss = episode_loss(scores, moves, baselines)
        loss.backward()
        with torch.no_grad():
            scores -= learning_rate * scores.grad
        scores.grad.zero_()
        if use_baseline:
            rewards = [reward for _, _, reward in moves]
            credits = rewards_to_go(rewards)
            for (position, _, _), credit in zip(moves, credits):
                counts[position] += 1
                baselines[position] += (credit - baselines[position]) / counts[position]
        lengths.append(len(moves))
    return scores, lengths
