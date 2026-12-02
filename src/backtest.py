"""Volatility-scaled long-only sector backtest with 5 bp round-trip transaction costs."""
import argparse
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C

MODEL_ORDER = [
    "buyhold",
    "naive",
    "har",
    "garch",
    "lstm",
    "stgnn-nograph",
    "stgnn-static",
    "stgnn-corr",
    "stgnn-sym",
    "stgnn",
]


def order_models(names):
    rank = {m: i for i, m in enumerate(MODEL_ORDER)}
    return sorted(names, key=lambda m: (rank.get(m, len(MODEL_ORDER)), m))


def compute_rolling_corr_matrices(ret_df: pd.DataFrame, target_dates: pd.DatetimeIndex, window: int = 60):
    """For each target date t, compute 60-day return correlation matrix strictly through t-1."""
    all_dates = ret_df.index
    ret_vals = ret_df.values
    date_to_pos = {d: i for i, d in enumerate(all_dates)}
    corrs = {}
    for d in target_dates:
        pos = date_to_pos[d]
        start = max(0, pos - window)
        hist = ret_vals[start:pos]
        if len(hist) < 2:
            corrs[d] = np.eye(ret_vals.shape[1], dtype=np.float64)
        else:
            c = np.corrcoef(hist, rowvar=False)
            c = np.nan_to_num(c, nan=0.0)
            np.fill_diagonal(c, 1.0)
            corrs[d] = c
    return corrs


def simulate_vol_managed(
    fc_test: pd.DataFrame,
    simple_ret_test: pd.DataFrame,
    corr_map: dict,
    target_ann_vol: float = 0.10,
    cost_bps_roundtrip: float = C.COST_BPS_ROUNDTRIP,
):
    """Run inverse-vol, vol-targeted portfolio with drift-adjusted turnover costs."""
    dates = simple_ret_test.index
    T, N = simple_ret_test.shape
    target_daily_vol = target_ann_vol / np.sqrt(C.TRADING_DAYS)
    one_way_cost = (cost_bps_roundtrip / 2.0) * 1e-4

    s_mat = np.sqrt(np.maximum(fc_test.values, 1e-12))
    r_mat = simple_ret_test.values

    prev_post_w = np.zeros(N, dtype=np.float64)
    net_rets = np.zeros(T, dtype=np.float64)
    turnovers = np.zeros(T, dtype=np.float64)

    for t in range(T):
        d = dates[t]
        s = s_mat[t]
        inv_s = 1.0 / s
        w_unscaled = inv_s / np.sum(inv_s)

        R = corr_map[d]
        cov_est = (w_unscaled * s) @ R @ (w_unscaled * s)
        sigma_p = float(np.sqrt(max(cov_est, 1e-16)))

        k = min(1.0, target_daily_vol / sigma_p)
        target_w = k * w_unscaled

        turnover = float(np.sum(np.abs(target_w - prev_post_w)))
        cost = one_way_cost * turnover

        asset_rets = r_mat[t]
        gross_ret = float(np.dot(target_w, asset_rets))
        net_ret = gross_ret - cost

        net_rets[t] = net_ret
        turnovers[t] = turnover

        # Drift-adjusted end-of-day weights before next day's rebalance
        denom = 1.0 + gross_ret
        if denom > 1e-8:
            prev_post_w = target_w * (1.0 + asset_rets) / denom
        else:
            prev_post_w = np.zeros(N, dtype=np.float64)

    wealth = np.cumprod(1.0 + net_rets)
    return pd.Series(wealth, index=dates), net_rets, turnovers


def simulate_buyhold(simple_ret_test: pd.DataFrame, cost_bps_roundtrip: float = C.COST_BPS_ROUNDTRIP):
    """Equal-weight 1/N buy-and-hold, fully invested, no rebalancing after initial entry on day 1."""
    dates = simple_ret_test.index
    T, N = simple_ret_test.shape
    one_way_cost = (cost_bps_roundtrip / 2.0) * 1e-4
    r_mat = simple_ret_test.values

    w = np.full(N, 1.0 / N, dtype=np.float64)
    net_rets = np.zeros(T, dtype=np.float64)
    turnovers = np.zeros(T, dtype=np.float64)

    for t in range(T):
        turnover = 1.0 if t == 0 else 0.0
        cost = one_way_cost * turnover
        gross_ret = float(np.dot(w, r_mat[t]))
        net_rets[t] = gross_ret - cost
        turnovers[t] = turnover

        denom = 1.0 + gross_ret
        if denom > 1e-8:
            w = w * (1.0 + r_mat[t]) / denom

    wealth = np.cumprod(1.0 + net_rets)
    return pd.Series(wealth, index=dates), net_rets, turnovers


def perf_summary(name: str, wealth: pd.Series, net_rets: np.ndarray, turnovers: np.ndarray) -> dict:
    T = len(net_rets)
    ann_ret = float(wealth.iloc[-1] ** (C.TRADING_DAYS / T) - 1.0)
    daily_std = float(np.std(net_rets, ddof=1))
    ann_vol = daily_std * np.sqrt(C.TRADING_DAYS)
    sharpe = float((np.mean(net_rets) / daily_std) * np.sqrt(C.TRADING_DAYS)) if daily_std > 0 else 0.0

    running_max = np.maximum.accumulate(wealth.values)
    drawdowns = wealth.values / running_max - 1.0
    max_dd = float(np.min(drawdowns))
    avg_turnover = float(np.mean(turnovers))

    return {
        "model": name,
        "ann_return": round(ann_ret * 100.0, 2),
        "ann_vol": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 3),
        "max_drawdown": round(max_dd * 100.0, 2),
        "turnover": round(avg_turnover * 100.0, 2),
    }


def plot_equity_curves(curves: dict):
    fig, ax = plt.subplots(figsize=(9, 4.8))

    # Plot gray baseline/ablation models first so stgnn and buyhold stand out clearly
    gray_models = [m for m in curves if m not in ("stgnn", "buyhold")]
    for i, m in enumerate(gray_models):
        s = curves[m]
        label = "Other models (baselines / ablations)" if i == 0 else None
        ax.plot(s.index, s.values, color="#999999", alpha=0.65, linewidth=1.1, label=label)

    if "buyhold" in curves:
        s = curves["buyhold"]
        ax.plot(s.index, s.values, color="black", linestyle="--", linewidth=1.6, label="Buy & Hold (1/N)")

    if "stgnn" in curves:
        s = curves["stgnn"]
        ax.plot(s.index, s.values, color="C1", linewidth=2.3, label="STGNN (dynamic spillover)")

    ax.set_title("Test-Period Cumulative Wealth (Net of 5 bp Round-Trip Costs)")
    ax.set_ylabel("Cumulative Wealth ($1 Initial)")
    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()

    fig.savefig(C.FIGURES / "equity_curves.pdf")
    fig.savefig(C.FIGURES / "equity_curves.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corr-window", type=int, default=60)
    ap.add_argument("--target-vol", type=float, default=0.10)
    args = ap.parse_args()

    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    ret = pd.read_parquet(C.PROC / "returns.parquet")[C.TICKERS].reindex(rv.index)
    split = C.split_of(rv.index)
    test_dates = rv.index[split == "test"]
    simple_ret_test = np.exp(ret.loc[test_dates]) - 1.0

    corr_map = compute_rolling_corr_matrices(ret, test_dates, window=args.corr_window)

    files = sorted(C.FORECASTS.glob("*__seed*.parquet"))
    grouped = defaultdict(list)
    for fp in files:
        model_name = fp.stem.split("__seed")[0]
        grouped[model_name].append(pd.read_parquet(fp)[C.TICKERS])

    valid_mean_fc = {}
    for m, fcs in grouped.items():
        if all(test_dates.isin(fc.index).all() for fc in fcs):
            arrs = [fc.reindex(test_dates)[C.TICKERS].values for fc in fcs]
            valid_mean_fc[m] = pd.DataFrame(np.mean(arrs, axis=0), index=test_dates, columns=C.TICKERS)
        else:
            print(f"Skipping {m}: forecast dates do not cover full test index of rv.parquet")

    curves = {}
    summaries = []

    bh_wealth, bh_rets, bh_to = simulate_buyhold(simple_ret_test)
    curves["buyhold"] = bh_wealth
    summaries.append(perf_summary("buyhold", bh_wealth, bh_rets, bh_to))

    for m in order_models(list(valid_mean_fc.keys())):
        w_ser, n_rets, to_arr = simulate_vol_managed(
            valid_mean_fc[m],
            simple_ret_test,
            corr_map,
            target_ann_vol=args.target_vol,
        )
        curves[m] = w_ser
        summaries.append(perf_summary(m, w_ser, n_rets, to_arr))

    df_port = pd.DataFrame(summaries)
    df_port = df_port.set_index("model").loc[order_models(df_port["model"].tolist())].reset_index()
    df_port.to_csv(C.TABLES / "portfolio_test.csv", index=False)

    plot_equity_curves(curves)

    print("=== TEST PORTFOLIO METRICS (net of 5 bp round-trip, drift-adjusted turnover, rf=0) ===")
    print(df_port.to_string(index=False))
    print(f"\nSaved {C.TABLES / 'portfolio_test.csv'} and {C.FIGURES / 'equity_curves.{pdf,png}'}")


if __name__ == "__main__":
    main()
