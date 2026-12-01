from reinforcement_learning.bandit import softmax, choose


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

def rewards_to_go(rewards):
    totals = []
    for i in range(len(rewards)):
        totals.append(sum(rewards[i:]))
    return totals

