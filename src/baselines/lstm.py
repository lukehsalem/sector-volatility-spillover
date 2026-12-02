"""LSTM volatility baseline without graph structure (shared features with STGNN)."""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import config as C
from src.features import Scaler, build_features, lognormal_correction, make_windows


class SectorLSTM(nn.Module):
    """Flattens (N sectors x F features) per day into N*F, applies LSTM -> Linear(H, N)."""

    def __init__(self, n_sectors: int, n_features: int, hidden: int = 64):
        super().__init__()
        self.n_sectors = n_sectors
        self.n_features = n_features
        self.lstm = nn.LSTM(
            input_size=n_sectors * n_features,
            hidden_size=hidden,
            batch_first=True,
        )
        self.head = nn.Linear(hidden, n_sectors)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, N, F) -> (B, L, N*F)
        b, l, n, f = x.shape
        out, _ = self.lstm(x.reshape(b, l, n * f))
        return self.head(out[:, -1, :])


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.tensor(arr.tolist(), dtype=torch.float32)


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

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)

    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    ret = pd.read_parquet(C.PROC / "returns.parquet")[C.TICKERS].reindex(rv.index)
    dates = rv.index

    feats, target = build_features(rv, ret)
    ends = make_windows(feats, target, dates, a.lookback)
    tgt_dates = dates[ends + 1]
    split = C.split_of(tgt_dates)
    tr = split == "train"

    sc = Scaler(feats[ends[tr]], target[ends[tr]])
    X = np.nan_to_num(sc.x(feats)).astype(np.float32)
    Y = sc.y(target).astype(np.float32)

    def batch(idx):
        win = idx[:, None] + np.arange(-a.lookback + 1, 1)[None, :]
        return _to_tensor(X[win]), _to_tensor(Y[idx])

    model = SectorLSTM(len(C.TICKERS), X.shape[-1], hidden=a.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    lossf = nn.MSELoss()

    tr_idx = ends[split == "train"]
    va_idx = ends[split == "val"]
    best, best_state, best_ep, bad = np.inf, None, 0, 0
    t0 = time.time()
    rng = np.random.default_rng(a.seed)

    for ep in range(a.epochs):
        model.train()
        for b in np.array_split(rng.permutation(tr_idx), max(1, len(tr_idx) // a.batch)):
            xb, yb = batch(b)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            xb, yb = batch(va_idx)
            vl = lossf(model(xb), yb).item()

        if vl < best - 1e-5:
            best, best_ep, bad = vl, ep, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break

    train_time = time.time() - t0
    model.load_state_dict(best_state)
    model.eval()

    out_idx = ends[split != "train"]
    t1 = time.time()
    with torch.no_grad():
        xb, _ = batch(out_idx)
        pred_std = np.array(model(xb).tolist(), dtype=np.float64)
    infer_ms_per_day = 1000.0 * (time.time() - t1) / len(out_idx)

    mu = sc.y_inv(pred_std)
    is_val = C.split_of(dates[out_idx + 1]) == "val"
    corr = lognormal_correction(target[out_idx][is_val] - mu[is_val])
    fc_vals = np.maximum(np.exp(mu + corr), 1e-12)

    fc = pd.DataFrame(fc_vals, index=dates[out_idx + 1], columns=C.TICKERS)
    fc.index.name = "date"
    fc.to_parquet(C.FORECASTS / f"lstm__seed{a.seed}.parquet")

    log = dict(
        name="lstm",
        args=vars(a),
        params=sum(p.numel() for p in model.parameters()),
        best_epoch=best_ep,
        best_val_mse_std=best,
        train_time_s=round(train_time, 2),
        infer_ms_per_day=round(infer_ms_per_day, 3),
        n_train=int(tr.sum()),
        n_val=int(is_val.sum()),
        n_test=int((~is_val).sum()),
    )
    (C.LOGS / f"lstm__seed{a.seed}.json").write_text(json.dumps(log, indent=2))
    print(json.dumps({k: log[k] for k in ("name", "best_epoch", "best_val_mse_std", "train_time_s", "params")}))


if __name__ == "__main__":
    main()
