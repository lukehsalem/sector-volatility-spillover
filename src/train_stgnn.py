"""Train the STGNN (and its ablations) and write forecasts in the shared contract format.

Examples
  python -m src.train_stgnn --graph dynamic --seed 0                 # full model
  python -m src.train_stgnn --graph none    --seed 0                 # w/o graph
  python -m src.train_stgnn --graph static  --seed 0                 # w/o dynamic rebuild
  python -m src.train_stgnn --graph corr    --seed 0                 # correlation instead of spillover
  python -m src.train_stgnn --graph sym     --seed 0                 # w/o direction
  python -m src.train_stgnn --graph dynamic --lookback 40 --tag L40  # sensitivity

Writes results/forecasts/{name}__seed{k}.parquet  (index = target date, cols = tickers, values = rv variance)
and    results/logs/{name}__seed{k}.json          (config, params, timings, best epoch)
Fit on train, early stopping on val, parameters frozen for test (no re-tuning on test).
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from src import config as C
from src.features import Scaler, build_features, lognormal_correction, make_windows
from src.models.stgnn import STGNN
from src.spillover import load_graph

NAMES = {"dynamic": "stgnn", "none": "stgnn-nograph", "static": "stgnn-static",
         "corr": "stgnn-corr", "sym": "stgnn-sym"}


def prep_graph(kind, A, tau):
    A = A.astype(np.float32).copy()
    N = A.shape[-1]
    A[:, np.arange(N), np.arange(N)] = 0.0
    if kind == "corr":
        A /= (N - 1)
    if tau > 0:
        A[A < tau] = 0.0
    return A


def add_connectedness(feats, dates, window):
    """Append per-node DY connectedness features that the row-normalized graph edges hide.

    Each receiver's in-edges sum to 1, so the GraphConv only sees how a node *reallocates* a
    constant unit of attention -- the regime *level* (total spillover, which co-moves with vol)
    is normalized away. We re-expose it as three node features computed from theta dated t
    (data through t only; no leakage), aligned to the panel dates:
      FROM_i = share of i's variance coming from others   (row-sum - theta_ii, receiver role)
      TO_j   = share of others' variance transmitted by j  (col-sum - theta_jj, transmitter role)
      total  = scalar total-spillover index, broadcast to every node (the regime level)
    """
    s = np.load(C.PROC / f"spill_W{window}.npz")
    sdates, theta, total = pd.DatetimeIndex(s["dates"]), s["theta"], s["total"]
    assert (sdates[: len(dates)] == dates).all(), "spillover dates must align with panel dates"
    diag = np.diagonal(theta, axis1=1, axis2=2)                       # (T, N)
    from_c = theta.sum(axis=2) - diag                                 # (T, N) receiver strength
    to_c = theta.sum(axis=1) - diag                                   # (T, N) transmitter strength
    tot_b = np.repeat(total[:, None], theta.shape[1], axis=1)         # (T, N) regime level
    conn = np.stack([from_c, to_c, tot_b], axis=-1)                   # (T, N, 3)
    return np.concatenate([feats, conn[: len(dates)]], axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="dynamic", choices=list(NAMES))
    ap.add_argument("--window", type=int, default=C.DY_WINDOW, help="DY rolling window (needs spill_W{W}.npz)")
    ap.add_argument("--lookback", type=int, default=20)
    ap.add_argument("--tau", type=float, default=0.0, help="edge threshold on spillover weights")
    ap.add_argument("--conn", action="store_true",
                    help="append per-node DY connectedness (FROM, TO, total index) as node features")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for sensitivity runs")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    name = NAMES[a.graph] + (f"-{a.tag}" if a.tag else "")

    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    ret = pd.read_parquet(C.PROC / "returns.parquet")[C.TICKERS]
    gdates, A = load_graph(a.graph, a.window)
    A = prep_graph(a.graph, A, a.tau)
    # Align everything on graph dates (graphs start after the first W days).
    rv, ret = rv.loc[gdates[0]:], ret.loc[gdates[0]:]
    assert (rv.index == gdates[: len(rv)]).all()
    dates = rv.index
    feats, target = build_features(rv, ret)
    if a.conn:
        feats = add_connectedness(feats, dates, a.window)

    ends = make_windows(feats, target, dates, a.lookback)
    tgt_dates = dates[ends + 1]
    split = C.split_of(tgt_dates)
    tr = split == "train"
    sc = Scaler(feats[ends[tr]], target[ends[tr]])  # train-only statistics
    X = np.nan_to_num(sc.x(feats)).astype(np.float32)
    Y = sc.y(target).astype(np.float32)

    def batch(idx):
        win = idx[:, None] + np.arange(-a.lookback + 1, 1)[None, :]
        return (torch.from_numpy(X[win]), torch.from_numpy(A[win]), torch.from_numpy(Y[idx]))

    model = STGNN(len(C.TICKERS), X.shape[-1], d=a.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    lossf = torch.nn.MSELoss()
    tr_idx, va_idx = ends[split == "train"], ends[split == "val"]
    best, best_state, best_ep, bad = np.inf, None, 0, 0
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    for ep in range(a.epochs):
        model.train()
        for b in np.array_split(rng.permutation(tr_idx), max(1, len(tr_idx) // a.batch)):
            xb, ab, yb = batch(b)
            opt.zero_grad(); loss = lossf(model(xb, ab), yb); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            xb, ab, yb = batch(va_idx); vl = lossf(model(xb, ab), yb).item()
        if vl < best - 1e-5:
            best, best_ep, bad = vl, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state); model.eval()

    out_idx = ends[split != "train"]
    t1 = time.time()
    with torch.no_grad():
        xb, ab, _ = batch(out_idx); pred_std = model(xb, ab).numpy()
    infer_ms_per_day = 1000 * (time.time() - t1) / len(out_idx)
    mu = sc.y_inv(pred_std)                                   # log rv forecast
    is_val = C.split_of(dates[out_idx + 1]) == "val"
    corr = lognormal_correction(target[out_idx][is_val] - mu[is_val])
    fc = pd.DataFrame(np.exp(mu + corr), index=dates[out_idx + 1], columns=C.TICKERS)
    fc.index.name = "date"
    fc.to_parquet(C.FORECASTS / f"{name}__seed{a.seed}.parquet")

    log = dict(name=name, args=vars(a), params=sum(p.numel() for p in model.parameters()),
               best_epoch=best_ep, best_val_mse_std=best, train_time_s=round(train_time, 2),
               infer_ms_per_day=round(infer_ms_per_day, 3), n_train=int(tr.sum()),
               n_val=int(is_val.sum()), n_test=int((~is_val).sum()))
    (C.LOGS / f"{name}__seed{a.seed}.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({k: log[k] for k in ("name", "best_epoch", "best_val_mse_std", "train_time_s", "params")}))


if __name__ == "__main__":
    main()
