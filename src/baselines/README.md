# Baselines (owner: Anneliese)

Each file is runnable as `python -m src.baselines.<name> [--seed k]` and writes forecasts exactly as in `CONTRACTS.md` section 2.

## naive.py
forecast(t) = rv(t-1). Five lines. Write val+test rows.

## har.py — HAR-RV (Corsi, 2009), log form
Per sector i: `log rv_{t+1} = b0 + bd*log rv_t + bw*log mean(rv_{t-4..t}) + bm*log mean(rv_{t-21..t}) + e`.
- Fit OLS on train dates (target date ≤ 2022-12-31). Refit expanding each day is cheap and fine too, if parameters only use data before the target date.
- Lognormal correction from val residuals.

## garch.py — GARCH(1,1) per sector
- `arch` package: `arch_model(100*ret_i, vol="GARCH", p=1, q=1, dist="t", mean="Constant")`.
- Fit on train returns; then roll through val+test with `res = am.fix(params)` style filtering (or refit with `last_obs`) so the forecast for t only uses returns through t-1. The `arch` docs call this `forecast(start=..., reindex=False)` with fixed params.
- Scale: GARCH forecasts close-to-close variance; the target is intraday GK variance (no overnight gap). Multiply GARCH forecasts by `c_i = mean(rv_i) / mean(garch_var_i)` computed on **train** dates. State this in the report.
- Note for the report: DCC-GARCH's variance forecasts equal the univariate GARCH ones; DCC only adds correlations. That is why the variance baseline is GARCH(1,1).

## lstm.py — LSTM without graph
- Inputs: `features.build_features` (same 5 features, same lookback 20, same train-only `Scaler`).
- Architecture: flatten the 11 sectors × 5 features per day into a 55-dim vector, LSTM(hidden 64) → Linear(64, 11). This is the "standard deep model that sees all sectors but has no graph."
- Train on train, early stop on val (patience 15), Adam 1e-3, seeds 0/1/2. Copy the training loop pattern from `src/train_stgnn.py`.
- Log params and train time to `results/logs/lstm__seed{k}.json` (efficiency table).

# Evaluation (owner: Anneliese)

## src/evaluate.py
- Load `rv.parquet` and every `results/forecasts/*.parquet`; group by model name (text before `__seed`).
- Metrics on each split, pooled over all sector-days, then mean ± std over seeds:
  - RMSE on annualized vol in %: `sqrt(252*rv)*100` vs the same transform of the forecast. ↓
  - QLIKE on variance: `rv/f - log(rv/f) - 1`. ↓ (Patton, 2011)
- Diebold-Mariano test (QLIKE loss differential, pooled daily mean across sectors, Newey-West variance, lag 5), `stgnn` seed-averaged forecast vs each model.
- Write the tables in `CONTRACTS.md` section 3. Also print a LaTeX version of the main table (best bold, second underlined, last row = % gain of `stgnn` over the best baseline).

## src/backtest.py — volatility-scaled long-only portfolio
For each model's (seed-averaged) forecasts, at the close of t-1:
1. Forecast vol `s_i = sqrt(f_i(t))`.
2. Inverse-vol weights `w_i ∝ 1/s_i`, sum to 1.
3. Portfolio vol estimate `sigma_p = sqrt(w' D R D w)`, D = diag(s), R = 60-day rolling correlation of returns through t-1.
4. Exposure `k = min(1, target_daily_vol / sigma_p)` with target = 10% annualized / sqrt(252). Rest in cash at 0%.
5. Final weights `k*w`; day-t return = `sum(k*w_i * (exp(ret_i(t)) - 1))`.
6. Cost: 5 bp round-trip → `2.5 bp × sum|Δweights|` per day (count drift-adjusted change if you want precision; simple |Δw| is acceptable, say which).
- Baseline `buyhold`: equal-weight 1/11, fully invested, no rebalancing cost after day 1.
- Metrics on test: annualized return, annualized vol, Sharpe (rf = 0, say so), max drawdown, average daily turnover.
- Plot equity curves; `stgnn` in orange (`C1`), others gray, buy-and-hold black dashed.
