import json
import zlib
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


def before_first_close_under(frame, minimum_price):
    below = frame["close"] < minimum_price
    if not below.any():
        return frame
    return frame.iloc[: below.argmax()]


def clean_shares(prices_root, flagged, minimum_days=1260, maximum_idle=0.5, minimum_price=0.05):
    kept = {}
    counts = Counter()
    for market in ("us", "us_dead"):
        for path in sorted((prices_root / f"market={market}").glob("*.parquet")):
            name = path.stem
            dates = flagged[(flagged["market"] == market) & (flagged["name"] == name)]["date"]
            frame = without_flagged(without_missing_closes(read_share(path)), dates)
            frame = before_first_close_under(frame, minimum_price)
            reason = rejection(frame, minimum_days, maximum_idle)
            if reason is None:
                kept[(market, name)] = frame
                counts["kept"] += 1
            else:
                counts[reason] += 1
    return kept, counts


def to_returns(frame):
    return pd.DataFrame(
        {
            "date": frame["date"].iloc[1:].to_numpy(),
            "log_return": log_returns(frame["close"].to_numpy()),
        }
    )


def with_corrections(returns, corrections):
    corrected = returns["date"].map(corrections).fillna(returns["log_return"])
    return returns.assign(log_return=corrected)


def is_unseen_share(market, name):
    return zlib.crc32(f"{market}/{name}".encode()) % 10 == 0


def split_by_date(frame, cutoff):
    before = frame[frame["date"] < cutoff].reset_index(drop=True)
    after = frame[frame["date"] >= cutoff].reset_index(drop=True)
    return before, after


def split_shares(kept, cutoff):
    train, unseen_shares, unseen_period = {}, {}, {}
    for (market, name), frame in kept.items():
        before, after = split_by_date(frame, cutoff)
        unseen_period[(market, name)] = after
        if is_unseen_share(market, name):
            unseen_shares[(market, name)] = before
        else:
            train[(market, name)] = before
    return train, unseen_shares, unseen_period


SNAPSHOT_COLUMNS = ["market", "name", "date", "log_return"]


def combine(shares):
    tables = [
        table.assign(market=market, name=name)
        for (market, name), table in shares.items()
    ]
    if not tables:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    return pd.concat(tables, ignore_index=True)[SNAPSHOT_COLUMNS]


def write_snapshot(folder, train, unseen_shares, unseen_period, details):
    folder.mkdir(parents=True, exist_ok=True)
    combine(train).to_parquet(folder / "train.parquet", index=False)
    combine(unseen_shares).to_parquet(folder / "unseen_shares.parquet", index=False)
    combine(unseen_period).to_parquet(folder / "unseen_period.parquet", index=False)
    (folder / "manifest.json").write_text(json.dumps(details, indent=2))
