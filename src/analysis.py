"""Data-analysis figures and the dataset statistics table (report Sec. Data & Analysis, slides 2-3).

  python -m src.analysis

Writes results/figures/*.pdf (vector, for the report) and *.png (for slides), and
results/tables/data_stats.csv, results/tables/net_spillover_by_period.csv.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.bbox": "tight", "figure.dpi": 150})
CALM = ("2019-04-01", "2019-12-31")
CRASH = ("2020-02-20", "2020-04-30")


def save(fig, name):
    fig.savefig(C.FIGURES / f"{name}.pdf"); fig.savefig(C.FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)


def stats_table(rv, ret):
    split = pd.Series(C.split_of(rv.index), index=rv.index)
    ann_vol = np.sqrt(C.TRADING_DAYS * rv) * 100
    rows = []
    for s in ["train", "val", "test"]:
        m = split == s
        rows.append({"split": s, "start": rv.index[m][0].date(), "end": rv.index[m][-1].date(),
                     "days": int(m.sum()), "mean_ann_vol_pct": ann_vol[m].values.mean().round(2),
                     "p95_ann_vol_pct": np.percentile(ann_vol[m].values, 95).round(2),
                     "mean_abs_ret_bp": (ret[m].abs().values.mean() * 1e4).round(1)})
    t = pd.DataFrame(rows)
    t.to_csv(C.TABLES / "data_stats.csv", index=False)
    per = pd.DataFrame({"mean_ann_vol_pct": ann_vol.mean().round(2),
                        "acf1_log_rv": [np.log(rv[c]).autocorr(1).round(3) for c in rv],
                        "acf22_log_rv": [np.log(rv[c]).autocorr(22).round(3) for c in rv]})
    per.to_csv(C.TABLES / "data_stats_by_sector.csv")
    print(t.to_string(index=False)); print(per.to_string())


def fig_rv(rv):
    ann = np.sqrt(C.TRADING_DAYS * rv) * 100
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.plot(ann.index, ann.values, lw=0.4, color="0.7")
    ax.plot(ann.index, ann.median(axis=1), lw=1.0, color="C1", label="cross-sector median")
    shade(ax)
    ax.set_ylabel("Annualized GK vol (%)"); ax.set_yscale("log"); ax.legend(frameon=False, loc="upper right")
    save(fig, "fig_rv_timeseries")


def shade(ax):
    ax.axvspan(pd.Timestamp("2023-01-01"), pd.Timestamp(C.VAL_END), color="C0", alpha=0.08, lw=0)
    ax.axvspan(pd.Timestamp(C.TEST_START), pd.Timestamp(C.TEST_END), color="C2", alpha=0.10, lw=0)


def fig_heatmaps(dates, theta):
    d = pd.DatetimeIndex(dates)
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.2))
    mats = []
    for (lo, hi) in (CALM, CRASH):
        m = theta[(d >= lo) & (d <= hi)].mean(0).copy() * 100
        np.fill_diagonal(m, np.nan); mats.append(m)
    vmax = np.nanmax(mats)
    for ax, m, title in zip(axes, mats, ["Calm: Apr-Dec 2019", "Crash: Feb 20-Apr 30 2020"]):
        im = ax.imshow(m, cmap="Oranges", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(C.TICKERS)), C.TICKERS, rotation=90, fontsize=7)
        ax.set_yticks(range(len(C.TICKERS)), C.TICKERS, fontsize=7)
        tot = np.nansum(m) / len(C.TICKERS)
        ax.set_title(f"{title}\ntotal spillover {tot:.1f}%", fontsize=9)
        ax.set_xlabel("transmitter j")
    axes[0].set_ylabel("receiver i")
    fig.colorbar(im, ax=axes, shrink=0.8, label="theta_ij (%)")
    save(fig, "fig_spillover_calm_vs_crash")


def fig_total(dates, total, rv):
    d = pd.DatetimeIndex(dates)
    med = (np.sqrt(C.TRADING_DAYS * rv) * 100).median(axis=1).reindex(d)
    fig, ax = plt.subplots(figsize=(7, 2.4))
    ax.plot(d, total, color="C1", lw=1.0, label="total spillover index")
    ax.set_ylabel("Total spillover (%)"); shade(ax)
    ax2 = ax.twinx(); ax2.plot(d, med.rolling(22).mean(), color="0.5", lw=0.8, label="median vol (22d avg)")
    ax2.set_ylabel("Ann. vol (%)", color="0.4"); ax2.spines["top"].set_visible(False)
    corr = np.corrcoef(total[22:], med.rolling(22).mean().values[22:])[0, 1]
    ax.set_title(f"Connectedness rises with turbulence (corr = {corr:.2f})", fontsize=9)
    save(fig, "fig_total_spillover")


def net_spillover(dates, theta):
    d = pd.DatetimeIndex(dates)
    N = theta.shape[1]
    off = theta.copy(); off[:, np.arange(N), np.arange(N)] = 0
    to_ = off.sum(axis=1); from_ = off.sum(axis=2)  # to others = column sum; from others = row sum
    net = pd.DataFrame((to_ - from_) * 100, index=d, columns=C.TICKERS)
    tbl = pd.DataFrame({"calm_2019": net.loc[CALM[0]:CALM[1]].mean(), "crash_2020": net.loc[CRASH[0]:CRASH[1]].mean(),
                        "full": net.mean()}).round(2)
    tbl.to_csv(C.TABLES / "net_spillover_by_period.csv"); print(tbl.to_string())
    fig, ax = plt.subplots(figsize=(7, 2.4))
    x = np.arange(N); w = 0.4
    ax.bar(x - w / 2, tbl["calm_2019"], w, color="0.7", label="calm 2019")
    ax.bar(x + w / 2, tbl["crash_2020"], w, color="C1", label="crash 2020")
    ax.axhline(0, color="k", lw=0.5); ax.set_xticks(x, C.TICKERS); ax.set_ylabel("Net spillover (%)")
    ax.legend(frameon=False); ax.set_title("Net transmitters (>0) vs receivers (<0)", fontsize=9)
    save(fig, "fig_net_spillover")


def main():
    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    ret = pd.read_parquet(C.PROC / "returns.parquet")[C.TICKERS]
    s = np.load(C.PROC / f"spill_W{C.DY_WINDOW}.npz")
    stats_table(rv, ret)
    fig_rv(rv)
    fig_heatmaps(s["dates"], s["theta"])
    fig_total(s["dates"], s["total"], rv)
    net_spillover(s["dates"], s["theta"])
    print(f"figures -> {C.FIGURES}")


if __name__ == "__main__":
    main()
