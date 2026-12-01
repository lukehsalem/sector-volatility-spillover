"""Quick TEST-set scoreboard for the STGNN and its ablations.

This is a fast internal sanity check, NOT the shared contract metrics (that is src/evaluate.py,
Anneliese's). For each model it pools the loss over every test sector-day, averages over seeds,
sorts by QLIKE, and shows each ablation's % change versus the full model (stgnn).

  QLIKE  = Patton (2011) robust loss  rv/h - log(rv/h) - 1   (>= 0, minimized at h = rv)
  RMSE   = sqrt(mean((h - rv)^2)) on variance units (same as rv.parquet); printed x1e4 to read

Test period only (split_of == 'test'); truth is rv.parquet. Usage: python -m src.quick_eval
"""
import numpy as np
import pandas as pd

from src import config as C

MODELS = ["stgnn", "stgnn-nograph", "stgnn-static", "stgnn-corr", "stgnn-sym"]
FULL = "stgnn"


def truth_test() -> pd.DataFrame:
    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    return rv[C.split_of(rv.index) == "test"]


def score(fc: pd.DataFrame, rv_test: pd.DataFrame):
    """Pooled (QLIKE, RMSE, n_days) over all test sector-days common to fc and rv_test."""
    idx = rv_test.index.intersection(fc.index)
    h = fc.loc[idx, C.TICKERS].to_numpy(float)
    y = rv_test.loc[idx, C.TICKERS].to_numpy(float)
    r = y / h
    qlike = float(np.mean(r - np.log(r) - 1.0))
    rmse = float(np.sqrt(np.mean((h - y) ** 2)))
    return qlike, rmse, len(idx)


def main():
    rv_test = truth_test()
    rows = []
    for m in MODELS:
        qs, rs, n = [], [], None
        for k in C.SEEDS:
            p = C.FORECASTS / f"{m}__seed{k}.parquet"
            if not p.exists():
                continue
            q, rmse, n = score(pd.read_parquet(p), rv_test)
            qs.append(q); rs.append(rmse)
        if not qs:
            print(f"(skip {m}: no forecast files found)")
            continue
        rows.append(dict(model=m, qlike_m=np.mean(qs), qlike_s=np.std(qs),
                         rmse_m=np.mean(rs), rmse_s=np.std(rs), seeds=len(qs), n=n))

    if not rows:
        print("No STGNN forecasts to evaluate — run src.train_stgnn first.")
        return

    df = pd.DataFrame(rows).sort_values("qlike_m").reset_index(drop=True)
    ref = df[df.model == FULL]
    fq = ref.qlike_m.iloc[0] if len(ref) else np.nan
    fr = ref.rmse_m.iloc[0] if len(ref) else np.nan

    print(f"\nTEST QLIKE / RMSE, pooled over {len(C.TICKERS)} sectors x {df.n.iloc[0]} days, "
          f"mean +/- std over seeds. % change vs full model ({FULL}).\n")
    head = f"{'model':<16}{'QLIKE (mean+/-std)':<24}{'dQLIKE%':>9}  {'RMSE x1e4 (mean+/-std)':<26}{'dRMSE%':>9}  {'seeds':>5}"
    print(head)
    print("-" * len(head))
    for _, r in df.iterrows():
        dq = "  ref  " if r.model == FULL else f"{(r.qlike_m - fq) / fq * 100:+8.1f}"
        dr = "  ref  " if r.model == FULL else f"{(r.rmse_m - fr) / fr * 100:+8.1f}"
        ql = f"{r.qlike_m:.4f} +/- {r.qlike_s:.4f}"
        rm = f"{r.rmse_m * 1e4:.3f} +/- {r.rmse_s * 1e4:.3f}"
        print(f"{r.model:<16}{ql:<24}{dq:>9}  {rm:<26}{dr:>9}  {int(r.seeds):>5}")

    # Explicit full-vs-nograph verdict (the question that actually matters).
    ng = df[df.model == "stgnn-nograph"]
    if len(ref) and len(ng):
        d = (ng.qlike_m.iloc[0] - fq) / fq * 100
        verb = "BEATS" if fq < ng.qlike_m.iloc[0] else "does NOT beat"
        print(f"\nFull model {verb} stgnn-nograph on QLIKE: "
              f"{fq:.4f} vs {ng.qlike_m.iloc[0]:.4f} "
              f"(nograph is {d:+.1f}% vs full; negative means the graph HURTS).")


if __name__ == "__main__":
    main()
