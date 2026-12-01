def step(position, action, length):
    new_position = max(0, position + (-1 if action == 0 else 1))
    reward = -1
    done = new_position == length - 1
    return new_position, reward, done
