import numpy as np
import pandas as pd
import torch

from projects.volatility_predictor.targets import with_targets


def windows(frame, days=22):
    logs = np.log(frame["volatility"])
    by_share = logs.groupby([frame["market"], frame["name"]], sort=False)
    table = np.column_stack([by_share.shift(back) for back in range(days - 1, -1, -1)])
    keep = ~np.isnan(table).any(axis=1)
    return table[keep], keep


def load_part(path, days=22):
    frame = with_targets(pd.read_parquet(path))
    table, keep = windows(frame, days)
    log_targets = np.log(frame["target"].to_numpy()[keep])
    return torch.from_numpy(table).float(), torch.from_numpy(log_targets).float()
