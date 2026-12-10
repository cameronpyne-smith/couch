from collections import Counter

import numpy as np
import pandas as pd


def log_returns(closes):
    assert (closes > 0).all()
    return np.diff(np.log(closes))


def read_share(path):
    data = pd.read_parquet(path, columns=["date", "close", "volume"]).sort_values(
        "date"
    )
    return data.reset_index(drop=True)


def has_bad_price(frame):
    return (frame["close"] <= 0).any()


def idle_share(frame):
    return (frame["volume"] <= 0).mean()


def rejection(frame, minimum_days=1260, maximum_idle=0.5):
    if has_bad_price(frame):
        return "bad_price"
    if len(frame) < minimum_days:
        return "short"
    if idle_share(frame) > maximum_idle:
        return "idle"
    return None


def without_flagged(frame, flagged_dates):
    flagged = frame["date"].isin(flagged_dates)
    return frame[~flagged].reset_index(drop=True)


def without_missing_closes(frame):
    return frame[frame["close"].notna()].reset_index(drop=True)


def clean_shares(prices_root, flagged, minimum_days=1260, maximum_idle=0.5):
    kept = {}
    counts = Counter()
    for market in ("us", "us_dead"):
        for path in sorted((prices_root / f"market={market}").glob("*.parquet")):
            name = path.stem
            dates = flagged[(flagged["market"] == market) & (flagged["name"] == name)]["date"]
            frame = without_flagged(without_missing_closes(read_share(path)), dates)
            reason = rejection(frame, minimum_days, maximum_idle)
            if reason is None:
                kept[(market, name)] = frame
                counts["kept"] += 1
            else:
                counts[reason] += 1
    return kept, counts
