"""HAR-RV baseline (Corsi, 2009) in log-variance form, fit per sector via OLS."""
import argparse

import numpy as np
import pandas as pd

from src import config as C
from src.features import lognormal_correction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.parse_args()

    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    log_rv = np.log(rv)

    # Predictors observed at close of t-1 for target day t
    x_d = log_rv.shift(1)
    x_w = np.log(rv.rolling(5).mean()).shift(1)
    x_m = np.log(rv.rolling(22).mean()).shift(1)

    split = C.split_of(rv.index)
    valid_x = (~x_d.isna().any(axis=1)) & (~x_w.isna().any(axis=1)) & (~x_m.isna().any(axis=1))

    tr_mask = (split == "train") & valid_x
    va_mask = (split == "val") & valid_x
    out_mask = (split != "train") & valid_x

    mu_out = np.zeros((out_mask.sum(), len(C.TICKERS)), dtype=np.float64)
    mu_val = np.zeros((va_mask.sum(), len(C.TICKERS)), dtype=np.float64)

    for j, ticker in enumerate(C.TICKERS):
        X_all = np.column_stack([
            np.ones(len(rv)),
            x_d[ticker].values,
            x_w[ticker].values,
            x_m[ticker].values,
        ])
        y_all = log_rv[ticker].values

        beta, _, _, _ = np.linalg.lstsq(X_all[tr_mask], y_all[tr_mask], rcond=None)
        mu_val[:, j] = X_all[va_mask] @ beta
        mu_out[:, j] = X_all[out_mask] @ beta

    resid_val = log_rv.loc[va_mask].values - mu_val
    corr = lognormal_correction(resid_val)
    fc_vals = np.maximum(np.exp(mu_out + corr), 1e-12)

    fc = pd.DataFrame(fc_vals, index=rv.index[out_mask], columns=C.TICKERS)
    fc.index.name = "date"
    fc.to_parquet(C.FORECASTS / "har__seed0.parquet")
    print(f"har: wrote {len(fc)} rows ({fc.index.min().date()}..{fc.index.max().date()})")


if __name__ == "__main__":
    main()
