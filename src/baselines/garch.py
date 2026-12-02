"""GARCH(1,1) volatility baseline per sector, variance-matched to Garman-Klass RV."""
import argparse
import warnings

from arch import arch_model
import numpy as np
import pandas as pd

from src import config as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.parse_args()

    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    ret = pd.read_parquet(C.PROC / "returns.parquet")[C.TICKERS].reindex(rv.index)

    split = C.split_of(rv.index)
    tr_mask = split == "train"
    out_mask = split != "train"
    first_out_pos = int(np.argmax(out_mask))

    fc_df = pd.DataFrame(index=rv.index[out_mask], columns=C.TICKERS, dtype=np.float64)
    fc_df.index.name = "date"
    scale_factors = {}

    for ticker in C.TICKERS:
        # Scale log returns by 100 for numerical stability in arch optimization
        y_pct = 100.0 * ret[ticker]
        y_train = y_pct.iloc[tr_mask]

        am_train = arch_model(y_train, vol="GARCH", p=1, q=1, dist="t", mean="Constant")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res_train = am_train.fit(disp="off")

        # In-sample conditional variance (convert back from pct^2 to raw variance)
        train_garch_var = (res_train.conditional_volatility.values ** 2) / 10000.0
        train_gk_rv = rv[ticker].iloc[tr_mask].values
        c_i = float(np.mean(train_gk_rv) / np.mean(train_garch_var))
        scale_factors[ticker] = c_i

        # Fix train-estimated parameters on full series; forecast(start=..., reindex=False)
        # generates 1-step-ahead variance for day t using returns strictly through t-1
        am_full = arch_model(y_pct, vol="GARCH", p=1, q=1, dist="t", mean="Constant")
        res_fixed = am_full.fix(res_train.params)
        fcast = res_fixed.forecast(horizon=1, start=first_out_pos - 1, reindex=False)

        # Row index d in fcast.variance corresponds to origin date d -> target date d+1
        var_1step = fcast.variance["h.1"].iloc[:-1].values / 10000.0
        scaled_var = np.maximum(c_i * var_1step, 1e-12)
        fc_df[ticker] = scaled_var

    fc_df.to_parquet(C.FORECASTS / "garch__seed0.parquet")
    c_vals = list(scale_factors.values())
    print(
        f"garch: wrote {len(fc_df)} rows ({fc_df.index.min().date()}..{fc_df.index.max().date()}); "
        f"scale c range [{min(c_vals):.3f}, {max(c_vals):.3f}]"
    )


if __name__ == "__main__":
    main()
