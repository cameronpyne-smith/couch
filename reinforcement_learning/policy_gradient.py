import torch


def autograd_update(logits, arm, reward, learning_rate, baseline=0.0):
    scores = torch.tensor(logits, dtype=torch.float64, requires_grad=True)
    log_probabilities = torch.log_softmax(scores, dim=0)
    loss = -(reward - baseline) * log_probabilities[arm]
    loss.backward()
    return (scores - learning_rate * scores.grad).detach().tolist()
