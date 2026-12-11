# Forecasting Volatility Spillover Across U.S. Equity Sectors

A spatio-temporal graph neural network (STGNN) that forecasts next-day realized volatility for the 11 SPDR sector ETFs over a directed Diebold-Yilmaz spillover graph. We score it on forecast error (RMSE, QLIKE) and on the drawdown of a volatility-scaled portfolio, and run ablations to test whether the graph helps and whether rebuilding it daily matters. Short version: the graph helps (removing it costs 3.9% QLIKE), but a static spillover graph does as well as the daily-rebuilt one on 2024–2025.

CIS 5930 / IDC 4290, Florida State University, Fall 2026. Anneliese English, Luke Salem.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data
Daily OHLC from Yahoo Finance via `yfinance`. We do not redistribute the data; this command downloads it and builds the panel:
```bash
python -m src.data          # writes data/processed/{rv,returns}.parquet
```
Offline development: `python -m src.data --synthetic` (same schema, fake numbers).

## Reproduce everything
```bash
bash scripts/run_all.sh
```

| Output | Command |
|---|---|
| Table: dataset statistics | `python -m src.analysis` → `results/tables/data_stats.csv` |
| Fig: spillover calm vs crash, total spillover index, net spillover | `python -m src.analysis` |
| Spillover graphs (W = 100/200/300) | `python -m src.spillover --window W` |
| Main table, DM tests | `python -m src.evaluate` |
| Portfolio table, equity curves | `python -m src.backtest` |
| Ablations | `python -m src.train_stgnn --graph {none,static,corr,sym} --seed k` |
| Fig: sensitivity, April 2025 case study, graph gain vs net spillover; tables: calm-vs-stress QLIKE, loss concentration | `python -m src.report_figures` |

Seeds 0, 1, 2 for every neural model. Hardware and runtimes are logged in `results/logs/`.

## Layout
```
src/config.py          universe, dates, splits, paths
src/data.py            download, Garman-Klass RV, aligned panel
src/spillover.py       rolling VAR + generalized FEVD → directed graph per day
src/features.py        shared HAR-style node features, train-only scaling
src/models/stgnn.py    GraphConv → GRU → GraphConv
src/train_stgnn.py     training, early stopping, forecasts, ablations, sensitivity
src/analysis.py        data-analysis figures and stats table
src/baselines/         naive, HAR-RV, GARCH(1,1), LSTM
src/evaluate.py        RMSE, QLIKE, Diebold-Mariano
src/backtest.py        volatility-scaled long-only portfolio, 5 bp costs
src/report_figures.py  sensitivity, case-study and regime figures/tables for the report
CONTRACTS.md           file formats shared by all components
```

## Leakage controls
Scalers, the static-graph ablation, the GARCH scale factor, and the lognormal bias correction use train or validation data only. The graph dated *t* uses data through *t* and feeds the forecast for *t+1*. Hyperparameters are chosen on 2023 and frozen for 2024–2025.
