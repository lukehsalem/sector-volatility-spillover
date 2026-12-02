"""Score every model's forecasts and write the shared CONTRACTS.md §3 tables.

Produces, over the canonical model set (whatever forecasts exist in results/forecasts/):
  results/tables/metrics_val.csv          RMSE, QLIKE (mean +/- std over seeds), pooled over sectors
  results/tables/metrics_test.csv         same, test period
  results/tables/metrics_test_by_sector.csv   model x sector QLIKE (test, mean over seeds)
  results/tables/dm_test.csv              Diebold-Mariano: stgnn vs every other model, QLIKE loss

Metric definitions (identical to src.quick_eval):
  QLIKE = Patton (2011) robust loss  rv/h - log(rv/h) - 1   (>= 0, minimized at h = rv)
  RMSE  = sqrt(mean((h - rv)^2)) in variance units (same as rv.parquet)
  Metrics are pooled over all sector-days, computed per seed, then averaged over seeds.

The DM test uses the seed-averaged (ensemble) forecast of each model, a daily loss series =
mean QLIKE across sectors, a Newey-West HAC long-run variance, and the Harvey-Leybourne-Newbold
(1997) small-sample correction with forecast horizon h=1. A negative DM statistic means stgnn has
the lower loss (is better); the p-value is two-sided.

Deterministic baselines contribute seed0 only (std = 0). Sensitivity / fix variants (extra -tag
suffixes) are excluded from the main tables by default; pass --all to include every forecast file.

Usage: python -m src.evaluate [--all]
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from src import config as C

# The models named in CONTRACTS.md §2; the main tables use these (in this order) when present.
CANONICAL = ["naive", "har", "garch", "lstm", "stgnn",
             "stgnn-nograph", "stgnn-static", "stgnn-corr", "stgnn-sym"]
REF = "stgnn"  # the model every DM test compares against


def qlike_cells(h, y):
    """Element-wise Patton QLIKE on arrays of forecast h and realized variance y."""
    r = y / h
    return r - np.log(r) - 1.0


def truth(split: str) -> pd.DataFrame:
    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    return rv[C.split_of(rv.index) == split]


def seed_frames(model: str):
    """List of per-seed forecast DataFrames for a model (missing seeds skipped)."""
    out = []
    for k in C.SEEDS:
        p = C.FORECASTS / f"{model}__seed{k}.parquet"
        if p.exists():
            out.append(pd.read_parquet(p))
    return out


def present_models(include_all: bool):
    if include_all:
        names = sorted({p.name.split("__seed")[0] for p in C.FORECASTS.glob("*__seed*.parquet")})
        # keep canonical ordering first, then any extras alphabetically
        extras = [m for m in names if m not in CANONICAL]
        return [m for m in CANONICAL if m in names] + extras
    return [m for m in CANONICAL if seed_frames(m)]


def pooled_metrics(frames, tr: pd.DataFrame):
    """(qlike_mean, qlike_std, rmse_mean, rmse_std, n_days) pooled over sectors, over seeds."""
    qs, rs, n = [], [], 0
    for fc in frames:
        idx = tr.index.intersection(fc.index)
        n = len(idx)
        h = fc.loc[idx, C.TICKERS].to_numpy(float)
        y = tr.loc[idx, C.TICKERS].to_numpy(float)
        qs.append(float(np.mean(qlike_cells(h, y))))
        rs.append(float(np.sqrt(np.mean((h - y) ** 2))))
    return np.mean(qs), np.std(qs), np.mean(rs), np.std(rs), n


def metrics_table(models, tr):
    rows = []
    for m in models:
        frames = seed_frames(m)
        if not frames:
            continue
        qm, qsd, rm, rsd, n = pooled_metrics(frames, tr)
        rows.append(dict(model=m, qlike_mean=qm, qlike_std=qsd,
                         rmse_mean=rm, rmse_std=rsd, seeds=len(frames), n_days=n))
    return pd.DataFrame(rows).sort_values("qlike_mean").reset_index(drop=True)


def by_sector_qlike(models, test):
    """model x sector QLIKE on test, averaged over seeds."""
    rows = {}
    for m in models:
        frames = seed_frames(m)
        if not frames:
            continue
        per_seed = []
        for fc in frames:
            idx = test.index.intersection(fc.index)
            h = fc.loc[idx, C.TICKERS].to_numpy(float)
            y = test.loc[idx, C.TICKERS].to_numpy(float)
            per_seed.append(qlike_cells(h, y).mean(axis=0))  # (N,) per sector
        rows[m] = np.mean(per_seed, axis=0)
    return pd.DataFrame(rows, index=C.TICKERS).T  # rows=model, cols=sector


def ensemble_daily_loss(model, test):
    """Daily QLIKE loss (mean across sectors) of a model's seed-averaged forecast, on test."""
    frames = seed_frames(model)
    idx = test.index
    for fc in frames:
        idx = idx.intersection(fc.index)
    h = np.mean([fc.loc[idx, C.TICKERS].to_numpy(float) for fc in frames], axis=0)
    y = test.loc[idx, C.TICKERS].to_numpy(float)
    return pd.Series(qlike_cells(h, y).mean(axis=1), index=idx)


def dm_test(loss_ref: pd.Series, loss_other: pd.Series, h: int = 1):
    """Diebold-Mariano with Newey-West HAC variance + HLN correction. Returns (stat, p, better)."""
    idx = loss_ref.index.intersection(loss_other.index)
    d = (loss_ref.loc[idx] - loss_other.loc[idx]).to_numpy()
    n = len(d)
    dbar = d.mean()
    dev = d - dbar
    q = int(np.floor(4 * (n / 100) ** (2 / 9)))             # automatic Bartlett bandwidth
    lrv = float(np.mean(dev ** 2))
    for k in range(1, q + 1):
        w = 1 - k / (q + 1)
        lrv += 2 * w * float(np.mean(dev[k:] * dev[:-k]))
    stat = dbar / np.sqrt(lrv / n)
    stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)  # HLN small-sample correction
    p = float(2 * (1 - student_t.cdf(abs(stat), df=n - 1)))
    better = REF if dbar < 0 else loss_other.name
    return float(stat), p, better, n


def main():
    ap = argparse.ArgumentParser(description="Write the shared CONTRACTS §3 metrics tables.")
    ap.add_argument("--all", action="store_true",
                    help="include every forecast file (not just canonical models)")
    a = ap.parse_args()

    models = present_models(a.all)
    if not models:
        print("No forecasts in results/forecasts/ — run the models first.")
        return
    val, test = truth("val"), truth("test")

    mv = metrics_table(models, val)
    mt = metrics_table(models, test)
    mv.to_csv(C.TABLES / "metrics_val.csv", index=False)
    mt.to_csv(C.TABLES / "metrics_test.csv", index=False)

    sector = by_sector_qlike(models, test)
    sector.to_csv(C.TABLES / "metrics_test_by_sector.csv")

    dm_rows = []
    if REF in models:
        ref_loss = ensemble_daily_loss(REF, test)
        for m in models:
            if m == REF:
                continue
            other = ensemble_daily_loss(m, test)
            other.name = m
            stat, p, better, n = dm_test(ref_loss, other)
            dm_rows.append(dict(model=m, dm_stat=stat, p_value=p, better=better, n_days=n))
    dm = pd.DataFrame(dm_rows)
    dm.to_csv(C.TABLES / "dm_test.csv", index=False)

    # console summary
    present_baselines = [m for m in ("naive", "har", "garch", "lstm") if m in set(mt.model)]
    note = "" if present_baselines else "  (baselines not yet present; STGNN family only)"
    print(f"Evaluated {len(models)} model(s){note}. Wrote metrics_val/metrics_test/"
          f"metrics_test_by_sector/dm_test to {C.TABLES}.\n")
    show = mt.assign(QLIKE=mt.qlike_mean.map("{:.4f}".format) + " ± " + mt.qlike_std.map("{:.4f}".format),
                     RMSEx1e4=(mt.rmse_mean * 1e4).map("{:.3f}".format) + " ± " + (mt.rmse_std * 1e4).map("{:.3f}".format))
    print("TEST (sorted by QLIKE):")
    print(show[["model", "QLIKE", "RMSEx1e4", "seeds", "n_days"]].to_string(index=False))
    if dm_rows:
        print("\nDiebold-Mariano vs stgnn (negative stat = stgnn better; two-sided p):")
        print(dm.assign(dm_stat=dm.dm_stat.map("{:+.2f}".format),
                        p_value=dm.p_value.map("{:.3f}".format))[
              ["model", "dm_stat", "p_value", "better"]].to_string(index=False))


if __name__ == "__main__":
    main()
