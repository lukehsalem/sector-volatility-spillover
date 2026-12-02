"""GARCH(1,1) baseline per sector, variance-matched to GK. Owner: Anneliese (demo scaffold).

Fit GARCH(1,1)-t on 100*returns over the train span, then roll the conditional-variance
recursion h_t = omega + alpha*eps_{t-1}^2 + beta*h_{t-1} forward (so the day-t forecast uses
returns through t-1 only). Rescale to the intraday GK target by c_i = mean(rv_i)/mean(garch_i)
on TRAIN dates (close-to-close variance has an overnight gap the GK estimator does not).

Writes results/forecasts/garch__seed0.parquet. Usage: python -m src.baselines.garch
"""
import warnings

import numpy as np
import pandas as pd
from arch import arch_model

from src import config as C


def main():
    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    ret = pd.read_parquet(C.PROC / "returns.parquet")[C.TICKERS].reindex(rv.index)
    split = C.split_of(rv.index)
    is_train = split == "train"
    out = split != "train"

    fc = pd.DataFrame(index=rv.index, columns=C.TICKERS, dtype=float)
    for tk in C.TICKERS:
        r = ret[tk].fillna(0.0).to_numpy() * 100.0          # arch prefers ~O(1) scale
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = arch_model(r[is_train], vol="GARCH", p=1, q=1,
                             dist="t", mean="Constant").fit(disp="off")
        mu, omega = res.params["mu"], res.params["omega"]
        alpha, beta = res.params["alpha[1]"], res.params["beta[1]"]

        eps = r - mu
        h = np.empty_like(r)
        h[0] = float(np.var(r[is_train]))                   # stable init (train-return variance);
        for t in range(1, len(r)):                          # avoids explosion when alpha+beta>=1
            h[t] = omega + alpha * eps[t - 1] ** 2 + beta * h[t - 1]
        g = h / 1e4                                          # back to return-variance units
        c = rv[tk].to_numpy()[is_train].mean() / g[is_train].mean()
        fc[tk] = np.maximum(c * g, 1e-8)

    fc = fc[out]
    fc.index.name = "date"
    fc.to_parquet(C.FORECASTS / "garch__seed0.parquet")
    print(f"garch: wrote {len(fc)} rows x {len(C.TICKERS)} sectors")


if __name__ == "__main__":
    main()
