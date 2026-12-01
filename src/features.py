"""Shared feature construction for every neural model (STGNN and the LSTM baseline use the SAME inputs).

Per sector per day t (all computable at the close of t):
  0 log rv_t                      daily component (HAR "d")
  1 log mean(rv_{t-4..t})         weekly component (HAR "w")
  2 log mean(rv_{t-21..t})        monthly component (HAR "m")
  3 r_t                           close-to-close log return
  4 |r_t|
Target for the sample ending at t: log rv_{t+1}.

Standardization statistics are fit on TRAIN dates only (per sector, per feature).
"""
import numpy as np
import pandas as pd

from src import config as C

FEATURE_NAMES = ["log_rv_d", "log_rv_w", "log_rv_m", "ret", "abs_ret"]


def build_features(rv: pd.DataFrame, ret: pd.DataFrame):
    rv, ret = rv[C.TICKERS], ret[C.TICKERS].reindex(rv.index)
    feats = np.stack([
        np.log(rv),
        np.log(rv.rolling(5).mean()),
        np.log(rv.rolling(22).mean()),
        ret,
        ret.abs(),
    ], axis=-1)  # (T, N, F)
    target = np.log(rv).shift(-1).values  # (T, N): log rv_{t+1}
    return feats, target


class Scaler:
    def __init__(self, x_train: np.ndarray, y_train: np.ndarray):
        self.xm = np.nanmean(x_train, axis=0); self.xs = np.nanstd(x_train, axis=0) + 1e-8
        self.ym = np.nanmean(y_train, axis=0); self.ys = np.nanstd(y_train, axis=0) + 1e-8

    def x(self, a): return (a - self.xm) / self.xs
    def y(self, a): return (a - self.ym) / self.ys
    def y_inv(self, a): return a * self.ys + self.ym


def make_windows(feats, target, dates, L, valid_from=None):
    """Return list of (end_idx) such that window [end-L+1, end] is complete and target exists.

    The sample is labelled by its TARGET date dates[end+1]."""
    T = len(dates)
    ok = ~np.isnan(feats).any(axis=(1, 2))
    idx = []
    for e in range(L - 1, T - 1):
        if valid_from is not None and dates[e - L + 1] < valid_from:
            continue
        if ok[e - L + 1: e + 1].all() and not np.isnan(target[e]).any():
            idx.append(e)
    return np.array(idx)


def lognormal_correction(resid_log_val: np.ndarray) -> np.ndarray:
    """exp(mu) forecasts the median of rv; E[rv] = exp(mu + s^2/2). s^2 per sector from VAL residuals."""
    return 0.5 * np.nanvar(resid_log_val, axis=0)
