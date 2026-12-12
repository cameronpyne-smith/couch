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


def stack_shares(returns_by_share, length):
    pieces, starts = [], []
    offset = 0
    for returns in returns_by_share.values():
        if len(returns) < length:
            continue
        scaled, spread = scale(returns)
        pieces.append(scaled)
        starts.append(offset + np.arange(len(returns) - length + 1))
        offset += len(returns)
    if not pieces:
        return np.empty(0), np.empty(0, dtype=np.int64)
    return np.concatenate(pieces), np.concatenate(starts)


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
