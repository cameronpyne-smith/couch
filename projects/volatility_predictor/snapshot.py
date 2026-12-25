import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from projects.volatility_predictor.data import clean_shares, write_snapshot

RULES = {"minimum_days": 1260, "maximum_flat": 0.05, "huge_range": 0.5, "agreement": 0.5}
CUTOFF = "2024-01-01"

if __name__ == "__main__":
    prices_root, exclusions, second_source, out = (Path(part).expanduser() for part in sys.argv[1:5])
    flagged = pd.read_parquet(exclusions)
    kept, counts = clean_shares(
        prices_root, flagged, second_source, RULES["minimum_days"], RULES["maximum_flat"]
    )
    details = {
        "created": date.today().isoformat(),
        "source": "latent data/ohlcv, market=us and market=us_dead",
        "exclusions": exclusions.stem,
        "second_source": "Tiingo daily adjusted high and low, listed shares with a file only",
        "rules": RULES,
        "cutoff": CUTOFF,
        "unseen_share_rule": "crc32('market/name') % 10 == 0",
        "counts": dict(counts),
    }
    print(json.dumps(write_snapshot(out, kept, pd.Timestamp(CUTOFF), details), indent=2))
