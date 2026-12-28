# Sharpe's Express: a volatility predictor

Given a share's last 22 trading days, predict tomorrow's volatility as three bands: a range that should hold the true value 50%, 80% and 95% of the time.

Volatility here is one number per share per day, measured from the day's high and low: `log(high / low) / (2 * sqrt(log 2))`. A value of 0.02 means a typical move of about 2% that day.

This is a learning project. Not a basis for trading.

The model is named after a potato variety, as the trained models in this repository are. Sharpe's Express is a first early, the first crop out of the ground each year, and the Sharpe ratio divides return by volatility. This model forecasts one day's high-to-low volatility, a close relative of the quantity that ratio divides by; it does not predict the ratio. In file names it is `sharpes-express`.

## What is in it

| File | What it does |
|---|---|
| `snapshot.py`, `data.py` | Clean daily prices into three files: train, held-back shares, held-back period |
| `ranges.py`, `targets.py` | Measure each day's volatility and pair it with the next day's |
| `baselines.py` | Simple predictors to beat: a fixed guess, same as today, a recent average, HAR |
| `bands.py` | Turn a single prediction into bands, and shift a network's edges on check days |
| `scores.py` | Coverage, width and pinball loss, for all days and by calm, middle and stormy days |
| `inputs.py` | The four input blocks |
| `network.py`, `train.py` | The network and its training loop |
| `run.py` | Train and report against HAR |
| `predict.py` | Tomorrow's bands for every share in a price file |

Price data is read from `~/training-data/volatility-predictor/snapshot` and never stored in this repository. Run outputs go under `~/training-runs/volatility-predictor`.

## The model

A small network (two hidden layers of 128) with 69 inputs per share per day:

- **own**: the share's last 22 days of log volatility
- **market**: the average log volatility across all shares today, and its 5-day and 22-day averages
- **returns**: the share's last 22 daily log price moves
- **volume**: the share's last 22 days of log volume, relative to their own average

It outputs seven edges, the levels that tomorrow's log volatility should fall below 2.5%, 10%, 25%, 50%, 75%, 90% and 97.5% of the time. Pairs of edges make the three bands. It is trained with the pinball loss, which is lowest when each edge sits at its true level.

After training, each edge is shifted by a fixed amount measured on the last two years of train, which the network has not trained on. When predicting, the seven edges are put in rising order.

HAR, the baseline to beat, is a straight-line fit on today's log volatility and its 5-day and 22-day averages, with bands of fixed width around it.

## Run it

Train and report (about 4 minutes on a processor):

```
uv run python -m projects.volatility_predictor.run \
    ~/training-data/volatility-predictor/snapshot \
    ~/training-runs/volatility-predictor/<name> \
    0 own,market,returns,volume 30000 128 2022 0.3
```

The arguments after the two folders are: seed, input blocks, steps, width, the first check year, and the share of steps at the end over which the learning rate falls.

Predict the day after the latest day in a price file, or after a chosen day:

```
uv run python -m projects.volatility_predictor.predict \
    ~/training-runs/volatility-predictor/<name> <prices.parquet> <out.csv> [day]
```

The price file must hold the whole market, not one share, because the market block is an average over every share in it. The command warns when the chosen day has under half the usual number of shares.

## Results

Train is 4,553 shares from 1990 to 2023. Two parts are held back: 555 shares over the same years, and all shares from 2024 to 2026. Seed 0; three seeds agree to within 0.0001 on the loss.

Pinball loss, lower is better:

| | Held-back shares | Held-back period |
|---|---|---|
| HAR | 0.1016 | 0.0976 |
| Network | 0.0961 | 0.0939 |

Share of days inside each band, which should equal the band's name:

| | 50% | 80% | 95% |
|---|---|---|---|
| HAR, held-back shares | 49.9% | 79.9% | 94.9% |
| Network, held-back shares | 50.4% | 80.3% | 95.1% |
| HAR, held-back period | 51.1% | 81.2% | 95.7% |
| Network, held-back period | 49.2% | 79.1% | 94.6% |

The network's bands are also narrower in the held-back period: the 80% band is 1.065 wide in logs against HAR's 1.111.

Where HAR is weakest is at the extremes. On the calmest fifth and stormiest fifth of days its 80% band covers 78.5% and 78.0% of held-back shares; the network covers 80.2% and 80.5%.

Still open: in the held-back period the network's bands are about one point short, mostly on middle days (78.8% for the 80% band).

## Two traps

**A window of market history is a date stamp.** The first market block was the last 22 days of market-wide volatility. It scored best of all on the held-back shares and worst of all on the held-back period. Twenty-two market values identify the date, the held-back shares trade on the same dates as train, so the network learnt what happened next on each date. Three averages carry too little detail for that. Any input shared by every share on a date has to be judged on dates the network has not seen.

**Days the network trained on look easier than new days.** With all four blocks the 80% band covered 79.8% of the last train year and 78.3% of the held-back period. Adjusting the edges on days the network had trained on changed nothing, because it had already fitted them. Holding the last two years out of training and shifting the edges on those recovered about half the gap.

## Smaller findings

- Averaging logs beats averaging plain values for every baseline.
- A GARCH-style input added nothing to HAR.
- A flat learning rate left the by-stretch coverage swinging by up to 2.4 points between seeds; letting it fall over the last 30% of steps cut that to 0.3.
- Edges crossed on about 0.2% of days, nearly all days when a share's high equalled its low.
