"""Naive random-walk volatility baseline: forecast(t) = rv(t-1)."""
import argparse

import pandas as pd

from src import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.parse_args()

    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    fc = rv.shift(1)
    fc = fc.loc[C.split_of(fc.index) != "train"].copy()
    fc.index.name = "date"
    fc.to_parquet(C.FORECASTS / "naive__seed0.parquet")
    print(f"Saved naive__seed0.parquet with shape {fc.shape} ({fc.index.min().date()} to {fc.index.max().date()})")


if __name__ == "__main__":
    main()
