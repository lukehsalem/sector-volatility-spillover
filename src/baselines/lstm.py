"""LSTM baseline without graph. Owner: Anneliese (demo scaffold).

Same inputs as the STGNN (src.features: 5 HAR-style features, lookback 20, train-only Scaler),
but each day's 11x5 sector-feature block is flattened to a 55-vector and fed to a single
LSTM(hidden 64) -> Linear(64, 11). This is the "deep model that sees all sectors but no graph".
Fit on train, early stop on val; forecasts carry the lognormal correction from val residuals.

Writes results/forecasts/lstm__seed{k}.parquet and results/logs/lstm__seed{k}.json.
Usage: python -m src.baselines.lstm --seed 0
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src import config as C
from src.features import Scaler, build_features, lognormal_correction, make_windows


class LSTMBaseline(nn.Module):
    def __init__(self, n_nodes, n_feat, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_nodes * n_feat, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_nodes)

    def forward(self, x):                      # x (B, L, N, F)
        B, L, N, F = x.shape
        _, (hT, _) = self.lstm(x.reshape(B, L, N * F))
        return self.head(hT[-1])               # (B, N) standardized log rv_{t+1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lookback", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    ret = pd.read_parquet(C.PROC / "returns.parquet")[C.TICKERS]
    dates = rv.index
    feats, target = build_features(rv, ret)

    ends = make_windows(feats, target, dates, a.lookback)
    split = C.split_of(dates[ends + 1])
    tr = split == "train"
    sc = Scaler(feats[ends[tr]], target[ends[tr]])
    X = np.nan_to_num(sc.x(feats)).astype(np.float32)
    Y = sc.y(target).astype(np.float32)

    def batch(idx):
        win = idx[:, None] + np.arange(-a.lookback + 1, 1)[None, :]
        return torch.from_numpy(X[win]), torch.from_numpy(Y[idx])

    model = LSTMBaseline(len(C.TICKERS), X.shape[-1], hidden=a.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    lossf = nn.MSELoss()
    tr_idx, va_idx = ends[split == "train"], ends[split == "val"]
    best, best_state, best_ep, bad = np.inf, None, 0, 0
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    for ep in range(a.epochs):
        model.train()
        for b in np.array_split(rng.permutation(tr_idx), max(1, len(tr_idx) // a.batch)):
            xb, yb = batch(b)
            opt.zero_grad(); loss = lossf(model(xb), yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            xb, yb = batch(va_idx); vl = lossf(model(xb), yb).item()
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
    with torch.no_grad():
        pred_std = model(batch(out_idx)[0]).numpy()
    mu = sc.y_inv(pred_std)
    is_val = C.split_of(dates[out_idx + 1]) == "val"
    corr = lognormal_correction(target[out_idx][is_val] - mu[is_val])
    fc = pd.DataFrame(np.exp(mu + corr), index=dates[out_idx + 1], columns=C.TICKERS)
    fc.index.name = "date"
    fc.to_parquet(C.FORECASTS / f"lstm__seed{a.seed}.parquet")

    log = dict(name="lstm", args=vars(a), params=sum(p.numel() for p in model.parameters()),
               best_epoch=best_ep, best_val_mse_std=best, train_time_s=round(train_time, 2))
    (C.LOGS / f"lstm__seed{a.seed}.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({k: log[k] for k in ("name", "best_epoch", "best_val_mse_std", "params")}))


if __name__ == "__main__":
    main()
