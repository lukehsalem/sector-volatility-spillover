"""Rolling Diebold-Yilmaz (2012) directional spillover graphs.

For each date t (once W days are available) we fit a VAR(p) by OLS on log RV over
[t-W+1, t] and compute the generalized forecast-error variance decomposition
(Pesaran-Shin 1998; Koop et al. 1996) at horizon H:

    theta_ij = sigma_jj^-1 * sum_h (e_i' A_h S e_j)^2 / sum_h (e_i' A_h S A_h' e_i)

row-normalized so each row sums to 1. theta_ij is the share of sector i's H-step
forecast-error variance caused by shocks to sector j, i.e. a directed edge j -> i.
The matrix dated t uses data through t only, so it may be used to forecast t+1.

Outputs data/processed/spill_W{W}.npz with
  dates  (T,)        datetime64
  theta  (T, N, N)   row-normalized GFEVD; rows = receivers, cols = transmitters
  total  (T,)        total spillover index = 100 * sum_{i!=j} theta_ij / N
Plus corr_W{W}.npz: rolling |correlation| of log RV over the same window (ablation graph).

Usage: python -m src.spillover [--window 200] [--lags 2] [--horizon 10]
"""
import argparse
import time

import numpy as np
import pandas as pd

from src import config as C


def fit_var_ols(Y: np.ndarray, p: int):
    """OLS VAR(p) with intercept. Y: (W, N). Returns lag matrices (p, N, N) and residual cov (N, N)."""
    W, N = Y.shape
    X = np.hstack([np.ones((W - p, 1))] + [Y[p - k - 1: W - k - 1] for k in range(p)])
    Yt = Y[p:]
    B, *_ = np.linalg.lstsq(X, Yt, rcond=None)  # (1 + N*p, N)
    resid = Yt - X @ B
    dof = max(W - p - (1 + N * p), 1)
    sigma = resid.T @ resid / dof
    Phi = np.stack([B[1 + k * N: 1 + (k + 1) * N].T for k in range(p)])  # Phi[k] multiplies y_{t-k-1}
    return Phi, sigma


def ma_coefficients(Phi: np.ndarray, H: int) -> np.ndarray:
    """MA(inf) coefficients A_0..A_{H-1}: A_h = sum_k Phi_k A_{h-k-1}, A_0 = I."""
    p, N, _ = Phi.shape
    A = np.zeros((H, N, N))
    A[0] = np.eye(N)
    for h in range(1, H):
        for k in range(min(p, h)):
            A[h] += Phi[k] @ A[h - k - 1]
    return A


def gfevd(Phi: np.ndarray, sigma: np.ndarray, H: int) -> np.ndarray:
    A = ma_coefficients(Phi, H)
    AS = A @ sigma                                   # (H, N, N)
    num = (AS ** 2).sum(axis=0) / np.diag(sigma)[None, :]   # (N, N): [i, j]
    den = np.einsum("hij,jk,hik->i", A, sigma, A)    # diag of sum_h A_h S A_h'
    theta = num / den[:, None]
    return theta / theta.sum(axis=1, keepdims=True)


def rolling_spillover(logrv: pd.DataFrame, W: int, p: int, H: int):
    Y = logrv.values
    T, N = Y.shape
    dates, thetas, corrs = [], [], []
    for t in range(W - 1, T):
        win = Y[t - W + 1: t + 1]
        win = (win - win.mean(0)) / win.std(0)  # scale-free VAR; GFEVD is scale-invariant anyway
        Phi, S = fit_var_ols(win, p)
        thetas.append(gfevd(Phi, S, H))
        corrs.append(np.abs(np.corrcoef(win.T)))
        dates.append(logrv.index[t])
    theta = np.stack(thetas)
    total = 100 * (theta.sum(axis=(1, 2)) - np.trace(theta, axis1=1, axis2=2)) / N
    return np.array(dates, dtype="datetime64[ns]"), theta, total, np.stack(corrs)


def load_graph(kind: str, W: int = C.DY_WINDOW):
    """Return (dates, A) for graph kind in {dynamic, static, corr, sym, none}.

    static uses the mean of TRAIN-period dynamic matrices only (no leakage)."""
    s = np.load(C.PROC / f"spill_W{W}.npz")
    dates, theta = pd.DatetimeIndex(s["dates"]), s["theta"]
    N = theta.shape[1]
    if kind == "dynamic":
        A = theta
    elif kind == "sym":
        A = 0.5 * (theta + theta.transpose(0, 2, 1))
    elif kind == "static":
        A = np.broadcast_to(theta[dates <= C.TRAIN_END].mean(0), theta.shape).copy()
    elif kind == "corr":
        A = np.load(C.PROC / f"corr_W{W}.npz")["corr"]
    elif kind == "none":
        A = np.broadcast_to(np.eye(N), theta.shape).copy()
    else:
        raise ValueError(kind)
    return dates, A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=C.DY_WINDOW)
    ap.add_argument("--lags", type=int, default=C.DY_LAGS)
    ap.add_argument("--horizon", type=int, default=C.DY_HORIZON)
    a = ap.parse_args()
    rv = pd.read_parquet(C.PROC / "rv.parquet")[C.TICKERS]
    t0 = time.time()
    dates, theta, total, corr = rolling_spillover(np.log(rv), a.window, a.lags, a.horizon)
    np.savez_compressed(C.PROC / f"spill_W{a.window}.npz", dates=dates, theta=theta, total=total,
                        tickers=np.array(C.TICKERS))
    np.savez_compressed(C.PROC / f"corr_W{a.window}.npz", dates=dates, corr=corr)
    pd.Series(total, index=pd.DatetimeIndex(dates), name="total_spillover").to_csv(
        C.TABLES / f"total_spillover_W{a.window}.csv")
    print(f"W={a.window} p={a.lags} H={a.horizon}: {len(dates)} graphs in {time.time()-t0:.1f}s; "
          f"total spillover mean {total.mean():.1f}, min {total.min():.1f}, max {total.max():.1f}")


if __name__ == "__main__":
    main()
