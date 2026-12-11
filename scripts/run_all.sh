#!/usr/bin/env bash
# Reproduces every table and figure in the report. Run from the repo root.
set -euo pipefail

python -m src.data                      # add --synthetic for offline dev
for W in 100 200 300; do python -m src.spillover --window $W; done
python -m src.analysis

# Baselines
python -m src.baselines.naive
python -m src.baselines.har
python -m src.baselines.garch
for s in 0 1 2; do python -m src.baselines.lstm --seed $s; done

# Full model + ablations (RQ1, RQ2)
for s in 0 1 2; do
  for g in dynamic none static corr sym; do python -m src.train_stgnn --graph $g --seed $s; done
done

# Sensitivity (RQ3): DY window, lookback, edge threshold
for s in 0 1 2; do
  python -m src.train_stgnn --window 100 --tag W100 --seed $s
  python -m src.train_stgnn --window 300 --tag W300 --seed $s
  for L in 5 10 40; do python -m src.train_stgnn --lookback $L --tag L$L --seed $s; done
  for t in 0.02 0.05; do python -m src.train_stgnn --tau $t --tag tau$t --seed $s; done
  python -m src.train_stgnn --graph static --window 100 --tag W100 --seed $s
  python -m src.train_stgnn --graph static --window 300 --tag W300 --seed $s
  python -m src.train_stgnn --conn --tag conn --seed $s
  python -m src.train_stgnn --conn --window 100 --tag connW100 --seed $s
done

# Validate every forecast against the CONTRACTS §2 format before scoring (halts on any failure).
python -m src.check_forecasts

python -m src.evaluate
python -m src.backtest
python -m src.report_figures
