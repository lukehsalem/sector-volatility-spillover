"""Single source of truth for paths, universe, and splits. Both teammates import from here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
FORECASTS = ROOT / "results" / "forecasts"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
LOGS = ROOT / "results" / "logs"
for _p in (RAW, PROC, FORECASTS, TABLES, FIGURES, LOGS):
    _p.mkdir(parents=True, exist_ok=True)

# 11 SPDR sector ETFs, alphabetical. Column order everywhere follows this list.
TICKERS = ["XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP", "XLRE", "XLU", "XLV", "XLY"]

DOWNLOAD_START = "2015-01-01"
DOWNLOAD_END = "2026-01-01"  # exclusive in yfinance

# XLC lists 2018-06-19, so the common 11-sector panel starts there.
# Split boundaries are inclusive end dates.
TRAIN_END = "2022-12-31"
VAL_END = "2023-12-31"
TEST_START = "2024-01-01"
TEST_END = "2025-12-31"

# Diebold-Yilmaz (2012) defaults: VAR(2), 200-day rolling window, 10-step horizon.
DY_WINDOW = 200
DY_LAGS = 2
DY_HORIZON = 10

TRADING_DAYS = 252
COST_BPS_ROUNDTRIP = 5.0
SEEDS = [0, 1, 2]


def split_of(dates):
    """Label each date 'train' | 'val' | 'test' (vectorized over a DatetimeIndex)."""
    import numpy as np
    import pandas as pd
    d = pd.DatetimeIndex(dates)
    return np.where(d <= TRAIN_END, "train", np.where(d <= VAL_END, "val", "test"))
