import numpy as np


def windows(frame, days=22):
    logs = np.log(frame["volatility"])
    by_share = logs.groupby([frame["market"], frame["name"]], sort=False)
    table = np.column_stack([by_share.shift(back) for back in range(days - 1, -1, -1)])
    keep = ~np.isnan(table).any(axis=1)
    return table[keep], keep
