
import math


def softmax(logits: list[float]) -> list[float]:
    exponentials = [math.exp(logit) for logit in logits]
    total = sum(exponentials)
    return [logit / total for logit in exponentials]

def pull(rates, arm, rng) -> int:
    return int(rates[arm] > rng.random())
