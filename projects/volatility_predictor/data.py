PRICES = ["open", "high", "low", "close"]


def without_impossible_bars(frame):
    positive = (frame[PRICES] > 0).all(axis=1)
    ordered = frame["high"] >= frame["low"]
    high_on_top = (frame["high"] >= frame["open"]) & (frame["high"] >= frame["close"])
    low_at_bottom = (frame["low"] <= frame["open"]) & (frame["low"] <= frame["close"])
    possible = positive & ordered & high_on_top & low_at_bottom
    return frame[possible].reset_index(drop=True)
