"""Naive random-walk baseline: forecast(t) = rv(t-1). Owner: Anneliese (demo scaffold).

Writes results/forecasts/naive__seed0.parquet (val + test rows) per CONTRACTS.md §2.
Usage: python -m src.baselines.naive
"""
import pandas as pd

from src import config as C


def main():
    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    fc = rv.shift(1)                                   # forecast for day t is rv(t-1)
    keep = C.split_of(rv.index) != "train"            # val + test
    fc = fc[keep].dropna()
    fc.index.name = "date"
    fc.to_parquet(C.FORECASTS / "naive__seed0.parquet")
    print(f"naive: wrote {len(fc)} rows ({fc.index.min().date()}..{fc.index.max().date()})")


if __name__ == "__main__":
    main()
