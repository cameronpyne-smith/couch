import json
from collections import Counter

import numpy as np
import pandas as pd

from projects.market_generator.data import split_shares, without_flagged

PRICES = ["open", "high", "low", "close"]
COLUMNS = ["date", *PRICES, "volume"]
SNAPSHOT_COLUMNS = ["market", "name", *COLUMNS]


def read_share(path):
    frame = pd.read_parquet(path, columns=COLUMNS).sort_values("date")
    return frame.reset_index(drop=True)


def read_symbol(path):
    return pd.read_parquet(path, columns=["symbol"])["symbol"].iloc[-1]


def read_second_source(path):
    frame = pd.read_parquet(path, columns=["date", "adjHigh", "adjLow"])
    return frame.rename(columns={"adjHigh": "high", "adjLow": "low"})


def without_impossible_bars(frame, tolerance=1e-9):
    positive = (frame[PRICES] > 0).all(axis=1)
    ordered = frame["high"] >= frame["low"]
    ceiling = frame["high"] * (1 + tolerance)
    floor = frame["low"] * (1 - tolerance)
    high_on_top = (ceiling >= frame["open"]) & (ceiling >= frame["close"])
    low_at_bottom = (floor <= frame["open"]) & (floor <= frame["close"])
    possible = positive & ordered & high_on_top & low_at_bottom
    return frame[possible].reset_index(drop=True)


def flat_share(frame):
    assert len(frame) > 0
    return float((frame["high"] == frame["low"]).mean())


def is_too_flat(frame, maximum_flat=0.05):
    return flat_share(frame) > maximum_flat


def log_range(frame):
    return np.log(frame["high"] / frame["low"])


def contradicted_dates(ours, theirs, huge=0.5, agreement=0.5):
    our_ranges = pd.DataFrame({"date": ours["date"], "ours": log_range(ours)})
    their_ranges = pd.DataFrame({"date": theirs["date"], "theirs": log_range(theirs)})
    both = our_ranges.merge(their_ranges.drop_duplicates("date"), on="date")
    contradicted = (both["ours"] > huge) & (both["theirs"] < agreement * both["ours"])
    return both.loc[contradicted, "date"].tolist()


def rejection(frame, minimum_days=1260, maximum_flat=0.05):
    if len(frame) < minimum_days:
        return "short"
    if is_too_flat(frame, maximum_flat):
        return "flat"
    return None


def second_source_path(folder, market, symbol):
    if folder is None or market != "us" or not isinstance(symbol, str):
        return None
    path = folder / f"{symbol.upper()}.parquet"
    return path if path.exists() else None


def clean_shares(prices_root, flagged, second_source=None, minimum_days=1260, maximum_flat=0.05):
    kept = {}
    counts = Counter()
    for market in ("us", "us_dead"):
        for path in sorted((prices_root / f"market={market}").glob("*.parquet")):
            name = path.stem
            dates = flagged[(flagged["market"] == market) & (flagged["name"] == name)]["date"]
            raw = read_share(path)
            possible = without_impossible_bars(raw)
            frame = without_flagged(possible, dates)
            counts["impossible_bars"] += len(raw) - len(possible)
            counts["flagged_bars"] += len(possible) - len(frame)
            theirs = second_source_path(second_source, market, read_symbol(path))
            if theirs is not None:
                contradicted = contradicted_dates(frame, read_second_source(theirs))
                frame = without_flagged(frame, contradicted)
                counts["checked_shares"] += 1
                counts["contradicted_bars"] += len(contradicted)
            reason = rejection(frame, minimum_days, maximum_flat)
            counts["kept" if reason is None else reason] += 1
            if reason is None:
                kept[(market, name)] = frame
    return kept, counts


def combine(shares):
    tables = [
        table.assign(market=market, name=name)
        for (market, name), table in shares.items()
    ]
    if not tables:
        return pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    return pd.concat(tables, ignore_index=True)[SNAPSHOT_COLUMNS]


def summary(shares):
    return {"shares": len(shares), "days": sum(len(table) for table in shares.values())}


def write_snapshot(folder, kept, cutoff, details):
    train, unseen_shares, unseen_period = split_shares(kept, cutoff)
    unseen_period = {key: table for key, table in unseen_period.items() if len(table)}
    folder.mkdir(parents=True, exist_ok=True)
    parts = {"train": train, "unseen_shares": unseen_shares, "unseen_period": unseen_period}
    for name, shares in parts.items():
        combine(shares).to_parquet(folder / f"{name}.parquet", index=False)
    manifest = {**details, **{name: summary(shares) for name, shares in parts.items()}}
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest
