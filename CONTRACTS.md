# Interface contracts

These are the only things the two halves of the project share. If you follow them, nobody blocks anybody.
Do not change them without telling your partner.

## 1. Inputs (produced by `python -m src.data`)

| File | Shape | Meaning |
|---|---|---|
| `data/processed/rv.parquet` | date × 11 tickers | Garman-Klass **daily variance** (log-price units; 1e-4 = 1% daily vol). Floored at 1e-8. |
| `data/processed/returns.parquet` | date × 11 tickers | Close-to-close **log returns** from adjusted close. Same dates as `rv`. |

- Ticker/column order is always `config.TICKERS`.
- Panel is the common 11-sector window (XLC starts 2018-06-19) through 2025-12-31.
- Splits come from `config.split_of(dates)`: train ≤ 2022-12-31, val = 2023, test = 2024-01-01 … 2025-12-31.
- No internet? `python -m src.data --synthetic` writes fake data with the identical schema. Never report numbers from it.

## 2. Forecast files (every model writes one per seed)

`results/forecasts/{model}__seed{k}.parquet`

- **index** `date` = the **target** day *t* whose RV is forecast.
- **columns** = `config.TICKERS`.
- **values** = forecast of `rv` on day *t* (**variance**, same units as `rv.parquet`, strictly > 0).
- The forecast for *t* may use information through the close of *t-1* only.
- Must cover **every val and test date** (2023-01-01 … 2025-12-31). Train-period rows are optional.
- Deterministic models (naive, HAR, GARCH) write `__seed0` only. Neural models write seeds 0, 1, 2.
- If a model is fit in log space, apply the lognormal correction `exp(mu + 0.5 * s^2)` with `s^2` = per-sector variance of **validation** log residuals (`features.lognormal_correction`). QLIKE punishes the downward bias otherwise.

Model names (used verbatim in tables):

| name | owner | what |
|---|---|---|
| `naive` | Anneliese | rv_t as the forecast of rv_{t+1} (random walk) |
| `har` | Anneliese | HAR-RV (Corsi 2009) in logs, per sector, OLS |
| `garch` | Anneliese | GARCH(1,1) per sector on returns, variance-matched to GK |
| `lstm` | Anneliese | LSTM, no graph, same features as STGNN (`src/features.py`) |
| `stgnn` | Luke | full model, dynamic directed spillover graph |
| `stgnn-nograph` / `-static` / `-corr` / `-sym` | Luke | ablations |
| `stgnn-<tag>` | Luke | sensitivity runs |

## 3. Evaluation outputs (produced by `python -m src.evaluate` and `python -m src.backtest`)

| File | Contents |
|---|---|
| `results/tables/metrics_{val,test}.csv` | one row per model: RMSE, QLIKE (mean ± std over seeds), pooled over sectors |
| `results/tables/metrics_test_by_sector.csv` | model × sector QLIKE |
| `results/tables/dm_test.csv` | Diebold-Mariano p-values, `stgnn` vs every other model, QLIKE loss |
| `results/tables/portfolio_test.csv` | model × {ann. return, ann. vol, Sharpe, max drawdown, turnover}, net of 5 bp |
| `results/figures/equity_curves.pdf/.png` | cumulative net-of-cost wealth, test period |
