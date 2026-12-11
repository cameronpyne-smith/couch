import numpy as np

from arch import arch_model


def simulate_garch(days, omega, alpha, beta, rng):
    assert alpha + beta < 1
    random_numbers = rng.normal(size=days)
    returns = np.empty(days)
    variance = omega / (1 - alpha - beta)
    for i in range(days):
        returns[i] = np.sqrt(variance) * random_numbers[i]
        variance = omega + alpha * returns[i]**2 + beta * variance
    return returns


def fit_garch(returns):
    scaled = returns * 100
    model = arch_model(scaled, mean="Zero", vol="GARCH", p=1, q=1)
    result = model.fit(disp="off")
    omega = result.params["omega"]
    alpha = result.params["alpha[1]"]
    beta = result.params["beta[1]"]
    omega /= 10000
    return omega, alpha, beta
