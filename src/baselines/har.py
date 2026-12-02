"""HAR-RV baseline (Corsi 2009) in log form, per sector, OLS. Owner: Anneliese (demo scaffold).

Per sector:  log rv_{t+1} = b0 + bd*log rv_t + bw*log mean(rv_{t-4..t}) + bm*log mean(rv_{t-21..t}).
Fit OLS on train target-dates; forecast val+test. Lognormal bias correction uses val residuals.
Writes results/forecasts/har__seed0.parquet. Usage: python -m src.baselines.har
"""
import numpy as np
import pandas as pd

from src import config as C
from src.features import build_features, lognormal_correction


def main():
    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    ret = pd.read_parquet(C.PROC / "returns.parquet")[C.TICKERS]
    feats, target = build_features(rv, ret)            # feats (T,N,5); target[t]=log rv_{t+1}
    dates = rv.index
    N, T = len(C.TICKERS), len(dates)

    X = feats[:, :, 0:3]                               # HAR regressors: log daily/weekly/monthly
    tgt = np.full(T, "", dtype=object)                 # split of each sample's TARGET date dates[t+1]
    tgt[:-1] = C.split_of(dates[1:])
    valid = np.isfinite(X).all(axis=2) & np.isfinite(target)   # (T,N)

    mu = np.full((T, N), np.nan)
    for i in range(N):
        tr = valid[:, i] & (tgt == "train")
        Xtr = np.column_stack([np.ones(tr.sum()), X[tr, i, :]])
        beta, *_ = np.linalg.lstsq(Xtr, target[tr, i], rcond=None)
        pr = valid[:, i]                               # predict wherever features exist
        mu[pr, i] = np.column_stack([np.ones(pr.sum()), X[pr, i, :]]) @ beta

    resid_val = np.where((tgt == "val")[:, None] & valid, target - mu, np.nan)
    s2 = lognormal_correction(resid_val)               # (N,) per-sector lognormal correction

    sel = np.array([t for t in range(T - 1) if tgt[t] in ("val", "test") and valid[t].all()])
    fc = pd.DataFrame(np.exp(mu[sel] + s2[None, :]), index=dates[sel + 1], columns=C.TICKERS)
    fc.index.name = "date"
    fc.to_parquet(C.FORECASTS / "har__seed0.parquet")
    print(f"har: wrote {len(fc)} rows; lognormal s2 range [{s2.min():.3f}, {s2.max():.3f}]")


if __name__ == "__main__":
    main()
