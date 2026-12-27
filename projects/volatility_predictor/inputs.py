import numpy as np
import pandas as pd
import torch

from projects.volatility_predictor.targets import with_targets

BLOCKS = ("own", "market", "returns", "volume")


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


def shifted(series, frame, days):
    by_share = series.groupby([frame["market"], frame["name"]], sort=False)
    columns = [by_share.shift(back).to_numpy(np.float32) for back in range(days - 1, -1, -1)]
    return np.column_stack(columns)


def market_volatility(frame):
    return np.log(frame["volatility"]).groupby(frame["date"]).mean().sort_index()


def block(name, frame, market, days):
    if name == "own":
        return shifted(np.log(frame["volatility"]), frame, days)
    if name == "market":
        averages = [market.rolling(span, min_periods=1).mean() for span in (1, 5, days)]
        columns = [frame["date"].map(average).to_numpy(np.float32) for average in averages]
        return np.column_stack(columns)
    if name == "returns":
        closes = np.log(frame["close"])
        moves = closes.groupby([frame["market"], frame["name"]], sort=False).diff()
        return shifted(moves, frame, days)
    if name == "volume":
        table = shifted(np.log1p(frame["volume"]), frame, days)
        return table - table.mean(axis=1, keepdims=True)
    raise ValueError(name)


def inputs(frame, market=None, days=22, blocks=("own",)):
    table = np.column_stack([block(name, frame, market, days) for name in blocks])
    keep = ~np.isnan(table).any(axis=1)
    return table[keep], keep


def input_scale(table):
    centre = table.mean(axis=0)
    spread = table.std(axis=0)
    return centre, np.where(spread > 0, spread, 1.0).astype(table.dtype)
