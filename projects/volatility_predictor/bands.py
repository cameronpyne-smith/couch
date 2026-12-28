import numpy as np

def band_offsets(predicted, actual, rate):
    misses = np.log(actual) - np.log(predicted)
    tail = (1 - rate) / 2
    return np.quantile(misses, [tail, 1 - tail])

def band(predicted, offsets):
    lower = predicted * np.exp(offsets[0])
    upper = predicted * np.exp(offsets[1])
    return lower, upper

def share_offsets(predicted, actual, shares):
    misses = np.log(actual) - np.log(predicted)
    return np.quantile(misses, shares)

def log_edges(predicted, offsets):
    return np.log(predicted)[:, None] + np.asarray(offsets)

def edge_shifts(edges, actual, shares):
    return np.array([np.quantile(actual - edges[:, column], share) for column, share in enumerate(shares)])
