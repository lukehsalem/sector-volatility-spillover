"""Volatility-scaled long-only sector portfolio driven by each model's RV forecast.

Each day we hold the 11 SPDR sectors long-only with weights inversely proportional to the
model's forecast volatility (naive risk parity), fully invested (weights sum to 1). A model with
better variance forecasts should tilt away from sectors about to be turbulent, producing a
smoother, higher-Sharpe equity curve. Returns are net of COST_BPS_ROUNDTRIP on daily turnover.

Non-anticipative by construction: the weight for day t uses the forecast of day t's variance,
which was made with data through t-1 (CONTRACTS §2). Weights are formed over the whole forecast
horizon so turnover on the first test day is measured against the prior (val) day; all reported
metrics cover the test period only.

Writes results/tables/portfolio_test.csv (ann. return, ann. vol, Sharpe, max drawdown, turnover;
net of 5 bp) and results/figures/equity_curves.{pdf,png}. A static equal-weight book is included
as a benchmark row / curve. Usage: python -m src.backtest [--all]
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src.evaluate import present_models, seed_frames

COST = C.COST_BPS_ROUNDTRIP / 1e4  # fractional cost per unit of daily turnover (sum |dw|)


def ensemble_forecast(model: str) -> pd.DataFrame:
    """Seed-averaged variance forecast over all dates the model covers."""
    frames = seed_frames(model)
    idx = frames[0].index
    for fc in frames[1:]:
        idx = idx.intersection(fc.index)
    arr = np.mean([fc.loc[idx, C.TICKERS].to_numpy(float) for fc in frames], axis=0)
    return pd.DataFrame(arr, index=idx, columns=C.TICKERS)


def inverse_vol_weights(h: pd.DataFrame) -> pd.DataFrame:
    """Long-only weights ∝ 1/forecast-vol, normalized to sum 1 per day."""
    w = 1.0 / np.sqrt(h)
    return w.div(w.sum(axis=1), axis=0)


def net_returns(weights: pd.DataFrame, ret: pd.DataFrame):
    """(net daily return series, daily turnover series) aligned to `weights` dates."""
    idx = weights.index.intersection(ret.index)
    w = weights.loc[idx]
    r = ret.loc[idx, C.TICKERS]
    gross = (w * r).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1)
    turnover.iloc[0] = w.iloc[0].abs().sum()  # from flat at inception
    return gross - COST * turnover, turnover


def metrics(r: pd.Series, turnover: pd.Series) -> dict:
    n = len(r)
    wealth = (1 + r).cumprod()
    cagr = wealth.iloc[-1] ** (C.TRADING_DAYS / n) - 1
    ann_vol = r.std() * np.sqrt(C.TRADING_DAYS)
    sharpe = (r.mean() * C.TRADING_DAYS) / ann_vol if ann_vol > 0 else np.nan
    max_dd = (wealth / wealth.cummax() - 1).min()
    return dict(ann_return=cagr, ann_vol=ann_vol, sharpe=sharpe,
                max_drawdown=max_dd, turnover=turnover.mean() * C.TRADING_DAYS)


def main():
    ap = argparse.ArgumentParser(description="Vol-scaled long-only backtest (CONTRACTS §3).")
    ap.add_argument("--all", action="store_true", help="include every forecast file, not just canonical")
    a = ap.parse_args()

    ret = pd.read_parquet(C.PROC / "returns.parquet")[C.TICKERS]
    models = present_models(a.all)
    if not models:
        print("No forecasts in results/forecasts/ — run the models first.")
        return
    is_test = C.split_of(ret.index) == "test"
    test_dates = ret.index[is_test]

    rows, curves = {}, {}
    # Equal-weight benchmark (static 1/N), scored on the same test window.
    eweq = pd.DataFrame(1.0 / len(C.TICKERS), index=ret.index, columns=C.TICKERS)
    r_ew, to_ew = net_returns(eweq, ret)
    rows["equal_weight"] = metrics(r_ew[test_dates], to_ew[test_dates])
    curves["equal_weight"] = (1 + r_ew[test_dates]).cumprod()

    for m in models:
        h = ensemble_forecast(m)
        w = inverse_vol_weights(h)
        r, to = net_returns(w, ret)
        td = r.index.intersection(test_dates)
        rows[m] = metrics(r.loc[td], to.loc[td])
        curves[m] = (1 + r.loc[td]).cumprod()

    tbl = pd.DataFrame(rows).T
    tbl.index.name = "model"
    tbl = tbl.sort_values("sharpe", ascending=False)
    tbl.to_csv(C.TABLES / "portfolio_test.csv")

    # Equity curves figure.
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, w in curves.items():
        style = dict(lw=2.2, color="black") if name == "stgnn" else {}
        style = dict(lw=1.3, ls="--", color="grey") if name == "equal_weight" else style
        ax.plot(w.index, w.values, label=name, **style)
    ax.set_title("Volatility-scaled long-only sector portfolio — net cumulative wealth (test)")
    ax.set_ylabel("wealth (start = 1.0)"); ax.legend(fontsize=8, ncol=2); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(C.FIGURES / "equity_curves.pdf"); fig.savefig(C.FIGURES / "equity_curves.png", dpi=150)
    plt.close(fig)

    show = tbl.copy()
    for c in ("ann_return", "ann_vol", "max_drawdown"):
        show[c] = (show[c] * 100).map("{:+.1f}%".format)
    show["sharpe"] = show["sharpe"].map("{:.2f}".format)
    show["turnover"] = show["turnover"].map("{:.1f}x".format)
    print(f"Backtested {len(models)} model(s) + equal-weight benchmark, net of "
          f"{C.COST_BPS_ROUNDTRIP:.0f} bp. Wrote portfolio_test.csv and equity_curves.{{pdf,png}}.\n")
    print(show.to_string())


if __name__ == "__main__":
    main()
