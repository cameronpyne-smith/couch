import numpy as np

def log_error(predicted, actual):
    assert (predicted > 0).all()
    assert (actual > 0).all()
    miss = np.log(predicted) - np.log(actual)
    root_mean_squared_error = np.sqrt(np.mean(miss **2))
    return root_mean_squared_error

def coverage(lower, upper, actual):
    inside = (actual >= lower) & (actual <= upper)
    return inside.mean()
