import numpy as np


def log_returns(closes):
    assert (closes > 0).all()
    return np.diff(np.log(closes))
