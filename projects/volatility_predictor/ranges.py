import numpy as np

def range_volatility(high, low):
    assert (low > 0).all()
    assert (high >= low).all()

    volatility = np.log(high / low) / (2 * np.sqrt(np.log(2)))
    return volatility
