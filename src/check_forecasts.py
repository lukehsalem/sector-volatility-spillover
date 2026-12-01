"""Validate forecast parquet files against the CONTRACTS.md §2 contract.

Both teammates run this before `python -m src.evaluate` consumes the files, so a malformed
forecast is caught here rather than silently corrupting the shared metrics tables.

What it checks, per `results/forecasts/{model}__seed{k}.parquet`:
  1. Loads as a DataFrame.
  2. Index is a DatetimeIndex named "date", strictly increasing, with no duplicate dates.
  3. Columns are exactly `config.TICKERS` (same set AND order).
  4. Every value is numeric and finite (no NaN / inf).
  5. Every value is strictly > 0 (forecasts are variance, same units as rv.parquet).
  6. The index covers every val and test date (train rows are allowed, reported as info).

Across a whole directory it also checks the seed set per model: deterministic models
(naive, har, garch) must write seed0 only; neural models (lstm, stgnn*) must write seeds 0/1/2.

Usage:
  python -m src.check_forecasts                 # check every file in results/forecasts/
  python -m src.check_forecasts --model har     # check one model's seed file(s)
  python -m src.check_forecasts path/to/dir     # check a different directory (e.g. a smoke test)

Exit code is 0 iff everything checked passes, else 1 — so scripts/run_all.sh or CI can gate on it.
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C

# Deterministic baselines write seed0 only; everything else is a neural model (seeds 0/1/2).
DETERMINISTIC = {"naive", "har", "garch"}
FILENAME_RE = re.compile(r"^(?P<model>.+)__seed(?P<seed>\d+)$")


def expected_seeds(model: str) -> list[int]:
    return [0] if model in DETERMINISTIC else list(C.SEEDS)


def parse_name(path: Path):
    """('har', 0) from 'har__seed0.parquet'; (None, None) if it doesn't match the contract."""
    m = FILENAME_RE.match(path.stem)
    if not m:
        return None, None
    return m.group("model"), int(m.group("seed"))


def required_dates(rv_path: Path) -> pd.DatetimeIndex:
    """Val + test trading dates that every forecast must cover (authoritative = rv.parquet)."""
    rv = pd.read_parquet(rv_path)
    idx = pd.DatetimeIndex(rv.index)
    split = C.split_of(idx)
    return idx[(split == "val") | (split == "test")]


def check_file(path: Path, required: pd.DatetimeIndex) -> list[str]:
    """Return a list of contract violations for one forecast file; empty list means it passes."""
    problems: list[str] = []
    try:
        df = pd.read_parquet(path)
    except Exception as e:  # unreadable file is itself a violation
        return [f"could not read parquet: {e}"]

    # Be forgiving if a teammate wrote the dates as a column instead of the index.
    if not isinstance(df.index, pd.DatetimeIndex) and "date" in df.columns:
        df = df.set_index("date")

    # --- index ---
    if not isinstance(df.index, pd.DatetimeIndex):
        problems.append(f"index is not a DatetimeIndex (got {type(df.index).__name__})")
    else:
        if df.index.name != "date":
            problems.append(f"index name is {df.index.name!r}, expected 'date'")
        if not df.index.is_unique:
            dups = df.index[df.index.duplicated()].unique()
            problems.append(f"duplicate dates in index ({len(dups)}), e.g. {_fmt_dates(dups)}")
        if not df.index.is_monotonic_increasing:
            problems.append("index is not sorted ascending by date")

    # --- columns ---
    cols, want = list(df.columns), list(C.TICKERS)
    if cols != want:
        if set(cols) == set(want):
            problems.append("columns are the right set but WRONG ORDER (must match config.TICKERS)")
        else:
            missing = [t for t in want if t not in cols]
            extra = [c for c in cols if c not in want]
            problems.append(f"columns != config.TICKERS (missing={missing}, unexpected={extra})")

    # --- values: numeric, finite, strictly positive ---
    numeric = df.select_dtypes(include=[np.number])
    if numeric.shape[1] != df.shape[1]:
        bad = [c for c in df.columns if c not in numeric.columns]
        problems.append(f"non-numeric columns: {bad}")
    else:
        arr = df.to_numpy(dtype=float)
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        if n_nan or n_inf:
            problems.append(f"{n_nan} NaN and {n_inf} inf value(s); forecasts must be finite")
        finite = arr[np.isfinite(arr)]
        if finite.size and (finite <= 0).any():
            problems.append(f"{int((finite <= 0).sum())} non-positive value(s); forecasts are "
                            f"variance and must be > 0 (min={finite.min():.3g})")

    # --- coverage of val + test dates (only meaningful once the index is datetime) ---
    if isinstance(df.index, pd.DatetimeIndex):
        have = set(df.index)
        missing = [d for d in required if d not in have]
        if missing:
            problems.append(f"missing {len(missing)} required val/test date(s), "
                            f"e.g. {_fmt_dates(missing[:3])}")
    return problems


def _fmt_dates(dates) -> str:
    return ", ".join(pd.Timestamp(d).strftime("%Y-%m-%d") for d in list(dates)[:3])


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate forecast files against CONTRACTS.md §2.")
    ap.add_argument("directory", nargs="?", default=str(C.FORECASTS),
                    help="directory of forecast parquet files (default: results/forecasts/)")
    ap.add_argument("--model", default=None, help="only check files for this model name")
    ap.add_argument("--rv", default=str(C.PROC / "rv.parquet"),
                    help="rv.parquet used to derive the required val/test dates")
    a = ap.parse_args()

    rv_path = Path(a.rv)
    if not rv_path.exists():
        print(f"ERROR: {rv_path} not found — run `python -m src.data` first.", file=sys.stderr)
        return 2
    required = required_dates(rv_path)

    directory = Path(a.directory)
    pattern = f"{a.model}__seed*.parquet" if a.model else "*.parquet"
    files = sorted(directory.glob(pattern))
    if not files:
        where = f"model {a.model!r} in {directory}" if a.model else str(directory)
        print(f"No forecast files found for {where} — nothing to check.")
        # Asking for a specific model and finding nothing is a failure; an empty dir is not.
        return 1 if a.model else 0

    print(f"Checking {len(files)} file(s) in {directory}  "
          f"(require {len(required)} val+test dates)\n")
    any_fail = False
    by_model: dict[str, set[int]] = defaultdict(set)

    for path in files:
        problems = check_file(path, required)
        model, seed = parse_name(path)
        if model is None:
            problems.append("filename does not match '{model}__seed{k}.parquet'")
        else:
            by_model[model].add(seed)
        if problems:
            any_fail = True
            print(f"FAIL  {path.name}")
            for p in problems:
                print(f"        - {p}")
        else:
            print(f"PASS  {path.name}")

    # Seed-set check per model (only for models we actually found files for).
    seed_notes = []
    for model, seeds in sorted(by_model.items()):
        want = set(expected_seeds(model))
        missing, extra = want - seeds, seeds - want
        if missing:
            any_fail = True
            seed_notes.append(f"FAIL  {model}: missing seed file(s) {sorted(missing)} "
                              f"(expected {sorted(want)})")
        if extra:
            seed_notes.append(f"WARN  {model}: unexpected seed file(s) {sorted(extra)} "
                              f"(expected {sorted(want)})")
    if seed_notes:
        print("\nSeed coverage:")
        for n in seed_notes:
            print(f"  {n}")

    print("\n" + ("FAILED — fix the above before evaluating." if any_fail
                  else "All forecast files conform to the contract."))
    return 1 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main())
