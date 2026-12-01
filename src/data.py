"""Download daily OHLC for the 11 sector ETFs and build the realized-volatility panel.

Outputs (data/processed/):
  rv.parquet       date x ticker, Garman-Klass daily variance (log-price units, e.g. 1e-4 = 1% daily vol)
  returns.parquet  date x ticker, close-to-close log returns from adjusted close
  ohlc.parquet     raw OHLC + Adj Close, MultiIndex columns (field, ticker)

Usage:  python -m src.data            (downloads from Yahoo Finance)
        python -m src.data --synthetic (offline fake data with the same schema, for development)
"""
import argparse

import numpy as np
import pandas as pd

from src import config as C

RV_FLOOR = 1e-8  # GK can be ~0 on dead-flat days; floor keeps log() finite


def garman_klass(o, h, l, c):
    """Garman-Klass (1980) daily variance from one day's open/high/low/close."""
    hl = np.log(h / l)
    co = np.log(c / o)
    return 0.5 * hl**2 - (2 * np.log(2) - 1) * co**2


def download() -> pd.DataFrame:
    import yfinance as yf
    df = yf.download(C.TICKERS, start=C.DOWNLOAD_START, end=C.DOWNLOAD_END,
                     auto_adjust=False, progress=False, group_by="column")
    df.to_parquet(C.RAW / "ohlc_raw.parquet")
    return df


def synthetic(seed: int = 0) -> pd.DataFrame:
    """Fake OHLC with a shared volatility factor and a 2020-style crash; same schema as yfinance."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(C.DOWNLOAD_START, "2025-12-31")
    T, N = len(dates), len(C.TICKERS)
    common = np.zeros(T)
    for t in range(1, T):
        common[t] = 0.98 * common[t - 1] + 0.15 * rng.standard_normal()
    crash = (dates >= "2020-02-20") & (dates <= "2020-05-01")
    common[crash] += 1.5
    idio = np.zeros((T, N))
    for t in range(1, T):
        idio[t] = 0.95 * idio[t - 1] + 0.1 * rng.standard_normal(N)
    logvol = np.log(0.01) + 0.6 * common[:, None] + idio
    sig = np.exp(logvol)
    ret = sig * rng.standard_normal((T, N))
    close = 100 * np.exp(np.cumsum(ret, axis=0))
    open_ = close * np.exp(-ret * 0.3 + 0.002 * rng.standard_normal((T, N)))
    rng_hl = sig * np.abs(rng.standard_normal((T, N))) * 1.2
    high = np.maximum(open_, close) * np.exp(rng_hl / 2)
    low = np.minimum(open_, close) * np.exp(-rng_hl / 2)
    fields = {"Open": open_, "High": high, "Low": low, "Close": close, "Adj Close": close}
    df = pd.concat({f: pd.DataFrame(v, index=dates, columns=C.TICKERS) for f, v in fields.items()}, axis=1)
    xlc_start = pd.Timestamp("2018-06-19")
    df.loc[df.index < xlc_start, (slice(None), "XLC")] = np.nan
    df.index.name = "Date"
    return df


def build_panel(df: pd.DataFrame):
    o, h, l, c = (df[f][C.TICKERS] for f in ("Open", "High", "Low", "Close"))
    adj = df["Adj Close"][C.TICKERS]
    rv = garman_klass(o, h, l, c).clip(lower=RV_FLOOR)
    ret = np.log(adj).diff()
    # Common window: every ticker observed (drops pre-XLC history and the first return row).
    ok = rv.notna().all(axis=1) & ret.notna().all(axis=1)
    rv, ret = rv[ok], ret[ok]
    rv.index.name = ret.index.name = "date"
    rv = rv.loc[: C.TEST_END]
    ret = ret.loc[: C.TEST_END]
    return rv.astype("float64"), ret.astype("float64")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()
    df = synthetic() if args.synthetic else download()
    df.to_parquet(C.PROC / "ohlc.parquet")
    rv, ret = build_panel(df)
    rv.to_parquet(C.PROC / "rv.parquet")
    ret.to_parquet(C.PROC / "returns.parquet")
    split = pd.Series(C.split_of(rv.index), index=rv.index)
    print(f"panel {rv.index[0].date()} -> {rv.index[-1].date()}  days={len(rv)}  sectors={rv.shape[1]}")
    print(split.value_counts().reindex(["train", "val", "test"]).to_string())
    if args.synthetic:
        print("WARNING: synthetic data. Do not report these numbers.")


if __name__ == "__main__":
    main()
