import numpy as np


def simulate_garch(days, omega, alpha, beta, rng):
    assert alpha + beta < 1
    random_numbers = rng.normal(size=days)
    returns = np.empty(days)
    variance = omega / (1 - alpha - beta)
    for i in range(days):
        returns[i] = np.sqrt(variance) * random_numbers[i]
        variance = omega + alpha * returns[i]**2 + beta * variance
    return returns
