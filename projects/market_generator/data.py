import numpy as np
import pandas as pd


def log_returns(closes):
    assert (closes > 0).all()
    return np.diff(np.log(closes))

def read_share(path):
    data = pd.read_parquet(path, columns=["date", "close", "volume"]).sort_values("date")
    return data.reset_index(drop=True)
