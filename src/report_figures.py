"""Report-only figures and analyses: sensitivity, April 2025 case study, graph gain vs net spillover,
calm-vs-stress QLIKE, and loss concentration.

  python -m src.report_figures

Reads data/processed/rv.parquet, results/forecasts/*.parquet and results/tables/*.csv.
Writes results/figures/fig_{sensitivity,case_study,gain_vs_net}.pdf and
results/tables/{regime_qlike,loss_concentration}.csv.
"""
import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})


def seed_avg(model):
    fs = sorted(glob.glob(str(C.FORECASTS / f"{model}__seed*.parquet")))
    return sum(pd.read_parquet(f) for f in fs) / len(fs)


def seeds(model):
    return [pd.read_parquet(f) for f in sorted(glob.glob(str(C.FORECASTS / f"{model}__seed*.parquet")))]


def qlike(rv, f):
    r = rv / f
    return r - np.log(r) - 1


def fig_sensitivity():
    v = pd.read_csv(C.TABLES / "metrics_val.csv", index_col=0)
    sets = [("Lookback $L$", [5, 10, 20, 40], ["stgnn-L5", "stgnn-L10", "stgnn", "stgnn-L40"], 20),
            ("DY window $W$", [100, 200, 300], ["stgnn-W100", "stgnn", "stgnn-W300"], 200),
            (r"Edge threshold $\tau$", [0, 0.02, 0.05], ["stgnn", "stgnn-tau0.02", "stgnn-tau0.05"], 0)]
    fig, ax = plt.subplots(1, 3, figsize=(7, 1.9), sharey=True)
    for a, (lab, xs, ms, d) in zip(ax, sets):
        a.errorbar(xs, [v.loc[m, "qlike_mean"] for m in ms], yerr=[v.loc[m, "qlike_std"] for m in ms],
                   color="C1", marker="o", ms=3, lw=1, capsize=2)
        a.axvline(d, color="0.6", ls="--", lw=0.7)
        a.set_xlabel(lab); a.set_xticks(xs)
    ax[0].set_ylabel("Val QLIKE")
    fig.savefig(C.FIGURES / "fig_sensitivity.pdf"); plt.close(fig)


def fig_case_study(rv):
    ann = lambda x: np.sqrt(252 * x) * 100
    S, L, H = seed_avg("stgnn"), seed_avg("lstm"), seed_avg("har")
    idx = S.index[(S.index >= "2025-03-10") & (S.index <= "2025-05-30")]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.plot(idx, ann(rv.loc[idx]).median(axis=1), color="k", lw=1.2, label="Realized")
    ax.plot(idx, ann(H.loc[idx]).median(axis=1), color="0.65", lw=0.9, ls=":", label="HAR-RV")
    ax.plot(idx, ann(L.loc[idx]).median(axis=1), color="0.45", lw=0.9, ls="--", label="LSTM")
    ax.plot(idx, ann(S.loc[idx]).median(axis=1), color="C1", lw=1.3, label="STGNN")
    ax.set_ylabel("Ann. vol (%), sector median"); ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=3)); fig.autofmt_xdate()
    fig.savefig(C.FIGURES / "fig_case_study.pdf"); plt.close(fig)


def fig_gain_vs_net():
    t = pd.read_csv(C.TABLES / "metrics_test_by_sector.csv", index_col=0)
    g = (t.loc["stgnn-nograph"] - t.loc["stgnn"]) / t.loc["stgnn-nograph"] * 100
    x = pd.read_csv(C.TABLES / "net_spillover_by_period.csv", index_col=0)["crash_2020"]
    fig, ax = plt.subplots(figsize=(3.3, 2.2))
    ax.axhline(0, color="0.7", lw=0.6); ax.axvline(0, color="0.7", lw=0.6)
    ax.scatter(x, g[x.index], color="C1", s=18, zorder=3)
    for k in x.index:
        ax.annotate(k, (x[k], g[k]), xytext=(3, 2), textcoords="offset points", fontsize=6.5)
    b = np.polyfit(x, g[x.index], 1); xs = np.linspace(x.min(), x.max(), 10)
    ax.plot(xs, np.polyval(b, xs), color="0.5", ls="--", lw=0.8)
    ax.set_xlabel("Net spillover in 2020 crash (%)"); ax.set_ylabel("Graph gain, test QLIKE (%)")
    fig.savefig(C.FIGURES / "fig_gain_vs_net.pdf"); plt.close(fig)
    print(f"corr(graph gain, crash net spillover) = {np.corrcoef(x, g[x.index])[0, 1]:.2f}")


def regime_table(rv):
    test = rv.index[rv.index >= C.TEST_START]
    med = rv.loc[test].median(axis=1); thr = med.quantile(0.9)
    hi, lo = med.index[med >= thr], med.index[med < thr]
    rows = []
    for m in ["naive", "garch", "har", "lstm", "stgnn-nograph", "stgnn-corr", "stgnn-static", "stgnn"]:
        v = []
        for f in seeds(m):
            q = qlike(rv.loc[f.index.intersection(test)], f.loc[f.index.intersection(test)])
            v.append((q.loc[q.index.intersection(lo)].values.mean(), q.loc[q.index.intersection(hi)].values.mean()))
        v = np.array(v); rows.append((m, v[:, 0].mean(), v[:, 1].mean()))
    out = pd.DataFrame(rows, columns=["model", "calm_qlike", "stress_qlike"])
    out.to_csv(C.TABLES / "regime_qlike.csv", index=False)
    print(f"stress days: {len(hi)} (median ann. vol >= {np.sqrt(252 * thr) * 100:.1f}%)"); print(out.round(4))


def loss_concentration(rv):
    rows = []
    for m in ["stgnn", "lstm", "har"]:
        f = seed_avg(m); idx = f.index[f.index >= C.TEST_START]
        q = qlike(rv.loc[idx], f.loc[idx]); r = rv.loc[idx] / f.loc[idx]
        v = np.sort(q.values.ravel())[::-1]; tot = v.sum()
        rows.append(dict(model=m, top1=v[: int(len(v) * .01)].sum() / tot * 100,
                         top5=v[: int(len(v) * .05)].sum() / tot * 100,
                         apr2025=q.loc["2025-04-01":"2025-04-30"].values.sum() / tot * 100,
                         pct_under=(r > 1).values.mean() * 100,
                         loss_share_under=q.values[(r > 1).values].sum() / tot * 100,
                         median_ratio=np.median(r.values)))
    out = pd.DataFrame(rows); out.to_csv(C.TABLES / "loss_concentration.csv", index=False); print(out.round(3))


def main():
    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    fig_sensitivity(); fig_case_study(rv); fig_gain_vs_net(); regime_table(rv); loss_concentration(rv)


if __name__ == "__main__":
    main()
