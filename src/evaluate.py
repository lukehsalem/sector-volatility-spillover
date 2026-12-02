"""Evaluate all forecast files in results/forecasts/ on val and test splits."""
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

from src import config as C

BASELINES = ["naive", "har", "garch", "lstm"]
MODEL_ORDER = [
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


def rmse_ann_vol_pct(rv: np.ndarray, fc: np.ndarray) -> float:
    ann_rv = np.sqrt(C.TRADING_DAYS * rv) * 100.0
    ann_fc = np.sqrt(C.TRADING_DAYS * fc) * 100.0
    return float(np.sqrt(np.mean((ann_rv - ann_fc) ** 2)))


def qlike_matrix(rv: np.ndarray, fc: np.ndarray) -> np.ndarray:
    f_safe = np.maximum(fc, 1e-12)
    ratio = rv / f_safe
    return ratio - np.log(ratio) - 1.0


def diebold_mariano_nw(loss_other: np.ndarray, loss_bench: np.ndarray, max_lag: int = 5):
    """Two-sided Diebold-Mariano test with Newey-West HAC variance (Bartlett kernel)."""
    d = np.asarray(loss_other - loss_bench, dtype=np.float64)
    T = len(d)
    d_mean = float(np.mean(d))
    d_cent = d - d_mean

    gamma_0 = float(np.dot(d_cent, d_cent) / T)
    lrv = gamma_0
    for lag in range(1, min(max_lag, T - 1) + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        gamma_k = float(np.dot(d_cent[lag:], d_cent[:-lag]) / T)
        lrv += 2.0 * weight * gamma_k

    if lrv <= 0.0:
        return 0.0, 1.0

    dm_stat = d_mean / np.sqrt(lrv / T)
    p_val = float(2.0 * stats.t.sf(np.abs(dm_stat), df=T - 1))
    return float(dm_stat), p_val


def format_mean_std(mean_val: float, std_val: float, n_seeds: int, decimals: int = 3) -> str:
    if n_seeds <= 1:
        return f"{mean_val:.{decimals}f}"
    return f"{mean_val:.{decimals}f} ± {std_val:.{decimals}f}"


def evaluate_split(rv_split: pd.DataFrame, grouped_fcs: dict, models: list) -> pd.DataFrame:
    rows = []
    rv_vals = rv_split.values
    for m in models:
        rmses, qlikes = [], []
        for fc in grouped_fcs[m]:
            fc_sub = fc.reindex(rv_split.index)[C.TICKERS]
            if fc_sub.isna().any().any():
                raise ValueError(f"Model {m} has missing forecast values on split dates.")
            fc_vals = fc_sub.values
            rmses.append(rmse_ann_vol_pct(rv_vals, fc_vals))
            qlikes.append(float(np.mean(qlike_matrix(rv_vals, fc_vals))))

        n_seeds = len(rmses)
        rmse_m = float(np.mean(rmses))
        rmse_s = float(np.std(rmses, ddof=1)) if n_seeds > 1 else 0.0
        ql_m = float(np.mean(qlikes))
        ql_s = float(np.std(qlikes, ddof=1)) if n_seeds > 1 else 0.0

        rows.append(
            {
                "model": m,
                "n_seeds": n_seeds,
                "rmse_mean": rmse_m,
                "rmse_std": rmse_s,
                "qlike_mean": ql_m,
                "qlike_std": ql_s,
                "rmse": format_mean_std(rmse_m, rmse_s, n_seeds, decimals=2),
                "qlike": format_mean_std(ql_m, ql_s, n_seeds, decimals=4),
            }
        )
    return pd.DataFrame(rows)


def build_latex_table(df_test: pd.DataFrame, dm_df: pd.DataFrame) -> str:
    dm_map = {}
    if not dm_df.empty:
        dm_map = dict(zip(dm_df["model"], zip(dm_df["dm_stat"], dm_df["p_value"])))

    rmse_order = np.argsort(df_test["rmse_mean"].values)
    ql_order = np.argsort(df_test["qlike_mean"].values)
    rmse_best, rmse_second = rmse_order[0], rmse_order[1] if len(rmse_order) > 1 else -1
    ql_best, ql_second = ql_order[0], ql_order[1] if len(ql_order) > 1 else -1

    def style_cell(text: str, idx: int, best_idx: int, second_idx: int) -> str:
        tex = text.replace("±", r"$\pm$")
        if idx == best_idx:
            return rf"\textbf{{{tex}}}"
        if idx == second_idx:
            return rf"\underline{{{tex}}}"
        return tex

    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Model & RMSE (\% ann. vol) $\downarrow$ & QLIKE $\downarrow$ & DM stat ($p$-val) \\",
        r"\midrule",
    ]

    for i, row in df_test.iterrows():
        m = row["model"]
        rmse_str = style_cell(row["rmse"], i, rmse_best, rmse_second)
        ql_str = style_cell(row["qlike"], i, ql_best, ql_second)
        if m == "stgnn":
            dm_str = "---"
        elif m in dm_map:
            stat_v, p_v = dm_map[m]
            dm_str = f"{stat_v:.2f} ({p_v:.3f})"
        else:
            dm_str = "n/a"
        lines.append(f"{m} & {rmse_str} & {ql_str} & {dm_str} \\\\")

    # % gain of stgnn over best baseline
    base_rows = df_test[df_test["model"].isin(BASELINES)]
    stgnn_rows = df_test[df_test["model"] == "stgnn"]
    if not base_rows.empty and not stgnn_rows.empty:
        best_base_rmse = float(base_rows["rmse_mean"].min())
        best_base_ql = float(base_rows["qlike_mean"].min())
        st_rmse = float(stgnn_rows["rmse_mean"].iloc[0])
        st_ql = float(stgnn_rows["qlike_mean"].iloc[0])
        gain_rmse = 100.0 * (best_base_rmse - st_rmse) / best_base_rmse
        gain_ql = 100.0 * (best_base_ql - st_ql) / best_base_ql
        lines.append(r"\midrule")
        lines.append(
            rf"\% Gain vs. Best Baseline & {gain_rmse:+.2f}\% & {gain_ql:+.2f}\% & --- \\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dm-lag", type=int, default=5, help="Newey-West max lag for DM test")
    args = ap.parse_args()

    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    split = C.split_of(rv.index)
    rv_val = rv.loc[split == "val"]
    rv_test = rv.loc[split == "test"]

    files = sorted(C.FORECASTS.glob("*__seed*.parquet"))
    if not files:
        raise FileNotFoundError(f"No forecast parquet files found in {C.FORECASTS}")

    grouped = defaultdict(list)
    for fp in files:
        model_name = fp.stem.split("__seed")[0]
        df = pd.read_parquet(fp)[C.TICKERS]
        grouped[model_name].append(df)

    # Keep only models covering all val+test dates of current rv panel
    req_dates = rv.index[split != "train"]
    valid_grouped = {}
    for m, fcs in grouped.items():
        if all(req_dates.isin(fc.index).all() for fc in fcs):
            valid_grouped[m] = fcs
        else:
            print(f"Skipping {m}: forecast dates do not cover full val+test index of rv.parquet")

    models = order_models(list(valid_grouped.keys()))
    if not models:
        raise RuntimeError("No models matched the val+test dates in rv.parquet.")

    df_val = evaluate_split(rv_val, valid_grouped, models)
    df_test = evaluate_split(rv_test, valid_grouped, models)
    df_val.to_csv(C.TABLES / "metrics_val.csv", index=False)
    df_test.to_csv(C.TABLES / "metrics_test.csv", index=False)

    # Seed-averaged forecasts on test split for sector QLIKE and DM tests
    mean_fc_test = {}
    for m in models:
        arrs = [fc.reindex(rv_test.index)[C.TICKERS].values for fc in valid_grouped[m]]
        mean_fc_test[m] = np.mean(arrs, axis=0)

    sector_rows = []
    rv_test_vals = rv_test.values
    for m in models:
        ql_mat = qlike_matrix(rv_test_vals, mean_fc_test[m])
        sec_means = np.mean(ql_mat, axis=0)
        row = {"model": m}
        row.update({t: float(v) for t, v in zip(C.TICKERS, sec_means)})
        sector_rows.append(row)
    df_sector = pd.DataFrame(sector_rows)
    df_sector.to_csv(C.TABLES / "metrics_test_by_sector.csv", index=False)

    dm_rows = []
    if "stgnn" in mean_fc_test:
        stgnn_daily_ql = np.mean(qlike_matrix(rv_test_vals, mean_fc_test["stgnn"]), axis=1)
        for m in models:
            if m == "stgnn":
                continue
            m_daily_ql = np.mean(qlike_matrix(rv_test_vals, mean_fc_test[m]), axis=1)
            dm_stat, p_val = diebold_mariano_nw(m_daily_ql, stgnn_daily_ql, max_lag=args.dm_lag)
            dm_rows.append(
                {
                    "model": m,
                    "mean_qlike_diff": float(np.mean(m_daily_ql - stgnn_daily_ql)),
                    "dm_stat": dm_stat,
                    "p_value": p_val,
                }
            )
    else:
        print("Note: stgnn forecasts not found on current dates; writing empty dm_test.csv.")

    df_dm = pd.DataFrame(dm_rows, columns=["model", "mean_qlike_diff", "dm_stat", "p_value"])
    df_dm.to_csv(C.TABLES / "dm_test.csv", index=False)

    print("=== VALIDATION METRICS ===")
    print(df_val[["model", "n_seeds", "rmse", "qlike"]].to_string(index=False))
    print("\n=== TEST METRICS ===")
    print(df_test[["model", "n_seeds", "rmse", "qlike"]].to_string(index=False))
    if not df_dm.empty:
        print("\n=== DIEBOLD-MARIANO (stgnn vs model, test QLIKE) ===")
        print(df_dm.to_string(index=False))
    print("\n=== LATEX TEST TABLE ===")
    print(build_latex_table(df_test, df_dm))


if __name__ == "__main__":
    main()
