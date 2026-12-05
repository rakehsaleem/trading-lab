# Trading Lab

[![CI](https://github.com/rakehsaleem/trading-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/rakehsaleem/trading-lab/actions/workflows/ci.yml)

A research pipeline for forecasting the direction of a stock index (default: SPY) from daily
bars: fetch data, build features, train a gradient-boosted classifier, backtest it out of
sample, and predict from the latest completed bar.

The emphasis is on **getting the evaluation right** (no look-ahead, no target leakage,
training/serving parity) rather than on a profitable model. See [Current results](#current-results).

## Project structure

```
trading-lab/
├── pyproject.toml            # package metadata, dependencies, CLI entry point, ruff/pytest config
├── config/
│   └── config.example.yaml   # every setting the code reads; copy to config.yaml to override
├── src/trading_lab/
│   ├── cli.py                # `trading-lab` command
│   ├── config.py             # config loading + Settings
│   ├── paths.py              # project root and data/model directories
│   ├── ingestion.py          # Yahoo Finance download, partial-bar handling
│   ├── data.py               # OHLCV validation, raw/processed CSV I/O
│   ├── features.py           # causal, scale-free features + target (shared by train and predict)
│   ├── split.py              # chronological split with embargo
│   ├── model.py              # train / evaluate / save / load (+ metadata)
│   ├── backtest.py           # long/flat backtest, next-bar execution, costs
│   └── predict.py            # latest-bar prediction
├── notebooks/                # exploration and plots; call the package, outputs stripped
├── tests/                    # pytest: leakage, backtest accounting, data, CLI end-to-end
├── data/{raw,processed}/     # generated, git-ignored
└── models/                   # generated, git-ignored
```

## Setup

Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -e ".[notebooks,dev]" # or: pip install -r requirements.txt
pre-commit install                # strips notebook outputs and runs ruff on commit
```

For the notebooks, select this environment's interpreter as the kernel (in VS Code:
"Select Kernel" -> the `.venv` Python), otherwise `import trading_lab` fails.

## Usage

```bash
trading-lab fetch        # download daily bars to data/raw/<SYMBOL>_D1_<timestamp>.csv
trading-lab features     # build data/processed/<symbol>_featured.csv from the newest raw file
trading-lab train        # train, report train/test metrics, save models/<name>.json + .meta.json
trading-lab backtest     # out-of-sample backtest vs buy-and-hold (--save-csv out.csv for the daily frame)
trading-lab predict      # download latest bars and predict (--offline uses data/raw instead)

trading-lab run --fetch  # fetch -> features -> train -> backtest
```

`python -m trading_lab ...` works too. Every command reads `config/config.yaml` if it exists,
otherwise `config/config.example.yaml`; pass `--config path.yaml` to use another file.
Set `TRADING_LAB_ROOT` to keep data and models in a different directory.

Example `predict` output:

```
SPY close on 2026-12-04: 728.08 (data: Yahoo Finance)
P(close 5 trading days later is higher) = 55.3% -> UP
Model test accuracy 0.584 vs always-up 0.608, ROC AUC 0.517. Probabilities are uncalibrated.
```

The notebooks in `notebooks/` run the same steps with plots (equity curve, drawdown,
confusion matrix, feature importance).

## How the pipeline avoids look-ahead

| Risk | Guard | Test |
|---|---|---|
| Features using future bars | All features in `features.py` are causal | `test_features_do_not_use_future_rows` perturbs bars after *t* and checks features at ≤ *t* are bit-for-bit identical |
| Unknown targets labelled 0 | Target is NaN when `close[t+h]` is unknown; those rows are dropped | `test_target_is_nan_when_future_unknown` |
| Train labels overlapping the test period | Embargo of `horizon_days` rows between train and test | `test_no_train_label_reaches_into_test` |
| Trading on the same bar's close | `position_t = signal_{t-1}` | `test_position_uses_previous_signal`, `test_perfect_foresight_signal_cannot_capture_same_day_move` |
| Train/serve feature mismatch | One feature module; prediction uses the full history; model metadata lists its features and prediction refuses a mismatch | `test_model_with_other_features_is_rejected` |
| Non-stationary price levels | Features are returns, ratios and RSI; invariant to price scale (and to Yahoo's dividend adjustment) | `test_features_are_scale_free` |
| Partial intraday bar at prediction time | Dropped before 16:00 New York time | `test_partial_bar_dropped_during_session` |

Run all checks:

```bash
pytest
ruff check src tests
ruff format --check src tests
```

GitHub Actions (`.github/workflows/ci.yml`) runs the same checks on every push and pull request:
ruff lint and format, a check that notebooks have no committed outputs, and the test suite on
Ubuntu (Python 3.10 and 3.13) and Windows (Python 3.13). Tests never touch the network, so CI
results are deterministic.

## Current results

Daily SPY, 2007-2026, 5-day horizon, test period 2023-01 to 2026-11, 0.11% cost per position change
(`trading-lab run --fetch`, fresh install):

| | Accuracy | ROC AUC | Total return | Sharpe | Max drawdown |
|---|---|---|---|---|---|
| Model (long/flat) | 0.581 | 0.517 | 79.8% | 1.15 | -15.0% |
| Always up / buy-and-hold | 0.608 | 0.5 | 99.0% | 1.23 | -18.8% |

The model does not beat the trivial baselines, and its results are not stable: re-downloading
the same history (Yahoo's adjusted prices differ by ~1e-6 between downloads) or changing
library versions moves test accuracy between about 0.58 and 0.59 and the strategy's total
return between about 75% and 81%. Predictions are a research output, not a trading signal.
Next steps are walk-forward evaluation, a trend-following baseline, and probability calibration.
