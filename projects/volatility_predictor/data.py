import pandas as pd

PRICES = ["open", "high", "low", "close"]
COLUMNS = ["date", *PRICES, "volume"]


def read_share(path):
    frame = pd.read_parquet(path, columns=COLUMNS).sort_values("date")
    return frame.reset_index(drop=True)


def without_impossible_bars(frame):
    positive = (frame[PRICES] > 0).all(axis=1)
    ordered = frame["high"] >= frame["low"]
    high_on_top = (frame["high"] >= frame["open"]) & (frame["high"] >= frame["close"])
    low_at_bottom = (frame["low"] <= frame["open"]) & (frame["low"] <= frame["close"])
    possible = positive & ordered & high_on_top & low_at_bottom
    return frame[possible].reset_index(drop=True)


def flat_share(frame):
    assert len(frame) > 0
    return float((frame["high"] == frame["low"]).mean())


def is_too_flat(frame, maximum_flat=0.05):
    return flat_share(frame) > maximum_flat
