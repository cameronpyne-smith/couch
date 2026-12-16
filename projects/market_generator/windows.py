import numpy as np
import torch


def windows(returns, length):
    if len(returns) < length:
        return np.empty((0, length))
    return np.lib.stride_tricks.sliding_window_view(returns, length)


def scale(returns):
    spread = returns.std()
    assert spread > 0
    return returns / spread, spread


def describe(returns):
    spread = returns.std()
    assert spread > 0
    return np.array([np.log(spread), (returns == 0).mean()])


def standardise(descriptions):
    mean = descriptions.mean(axis=0)
    spread = descriptions.std(axis=0)
    return (descriptions - mean) / spread, mean, spread


def stack_shares(returns_by_share, length):
    pieces, starts, owners, descriptions = [], [], [], []
    offset = 0
    for returns in returns_by_share.values():
        if len(returns) < length:
            continue
        number = len(pieces)
        count = len(returns) - length + 1
        scaled, spread = scale(returns)
        pieces.append(scaled)
        descriptions.append(describe(returns))
        starts.append(offset + np.arange(count))
        owners.append(np.full(count, number))
        offset += len(returns)
    if not pieces:
        empty = np.empty(0, dtype=np.int64)
        return np.empty(0), empty, empty, np.empty((0, 2))
    return (
        np.concatenate(pieces),
        np.concatenate(starts),
        np.concatenate(owners),
        np.stack(descriptions),
    )


def take_windows(series, starts, length):
    offsets = torch.arange(length, device=series.device)
    return series[starts[:, None] + offsets]


def add_flags(windows):
    flags = torch.where(windows == 0, 1.0, -1.0).to(windows.dtype)
    return torch.cat([windows, flags], dim=1)


def apply_flags(flagged):
    length = flagged.shape[1] // 2
    returns, flags = flagged[:, :length], flagged[:, length:]
    return torch.where(flags > 0, 0.0, returns).to(flagged.dtype)


def days_before(starts, owners):
    firsts = starts[np.r_[0, np.flatnonzero(np.diff(owners)) + 1]]
    return starts - firsts[owners]


def flag_history(past, days):
    widest = past.shape[1]
    present = torch.arange(widest, device=past.device) >= widest - days[:, None]
    returns = torch.where(present, past, 0.0)
    flags = torch.where(present, torch.where(past == 0, 1.0, -1.0), 0.0)
    return torch.cat([returns, flags], dim=1).to(past.dtype)


def take_history(series, starts, days, widest):
    offsets = torch.arange(-widest, 0, device=series.device)
    past = series[(starts[:, None] + offsets).clamp(min=0)]
    return flag_history(past, days)

def describe(returns):
    assert returns.std() > 0
    first = np.log(returns.std())
    second = (returns == 0).mean()
    return np.array([first, second ])
