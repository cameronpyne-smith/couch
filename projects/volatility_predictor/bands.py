import numpy as np

def band_offsets(predicted, actual, rate):
    misses = np.log(actual) - np.log(predicted)
    tail = (1 - rate) / 2
    return np.quantile(misses, [tail, 1 - tail])
