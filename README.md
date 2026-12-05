# Trading Lab

[![CI](https://github.com/rakehsaleem/trading-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/rakehsaleem/trading-lab/actions/workflows/ci.yml)

A research pipeline for forecasting the direction of a stock index (default: SPY) from daily
bars: fetch data, build features, train a gradient-boosted classifier, backtest it out of
sample, and predict from the latest completed bar.

The emphasis is on **getting the evaluation right** (no look-ahead, no target leakage,
training/serving parity) rather than on a profitable model. See [Current results](#current-results).

**Trading agent:** `trading-lab agent` runs a validated strategy against an Alpaca account
(paper trading by default, with a kill switch, risk limits and a run ledger). See
[docs/AGENT.md](docs/AGENT.md).

**How it runs:** see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for flow charts of the pipeline,
the module map, the timing of a trading day and the walk-forward scheme.

```mermaid
flowchart LR
    YF[("Yahoo Finance")] -->|fetch| RAW[/"data/raw"/] -->|features| PROC[/"data/processed"/]
    PROC -->|train| MOD[/"models"/]
    PROC & MOD -->|backtest| BT(["single-split backtest"])
    PROC -->|walkforward| WF(["yearly out-of-sample report"])
    MOD -->|predict| PR(["P(up in 5 days)"])
```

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
│   ├── backtest.py           # long/flat backtest, next-open or close execution, costs, metrics
│   ├── baselines.py          # 200-day trend rule, always long
│   ├── evaluation.py         # walk-forward evaluation, calibration
│   └── predict.py            # latest-bar prediction
├── docs/ARCHITECTURE.md      # flow charts: pipeline, modules, timing, walk-forward
├── notebooks/                # exploration and plots; call the package, outputs stripped
├── tests/                    # pytest: leakage, backtest accounting, data, CLI end-to-end
├── data/{raw,processed}/     # generated, git-ignored
├── models/                   # generated, git-ignored
└── reports/                  # walk-forward output, generated, git-ignored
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
trading-lab walkforward  # retrain yearly, test each next year vs buy-and-hold and a trend rule -> reports/

trading-lab run --fetch  # fetch -> features -> train -> backtest
```

`python -m trading_lab ...` works too. Every command reads `config/config.yaml` if it exists,
otherwise `config/config.example.yaml`; pass `--config path.yaml` to use another file.
Set `TRADING_LAB_ROOT` to keep data and models in a different directory.

Example `predict` output:

```
SPY close on 2026-12-04: 728.08 (data: Yahoo Finance)
P(close 5 trading days later is higher) = 57.1% -> UP
Model test accuracy 0.596 vs always-up 0.601, ROC AUC 0.523. Probabilities are uncalibrated.
```

The notebooks in `notebooks/` run the same steps with plots (equity curve, drawdown,
confusion matrix, feature importance, walk-forward equity and calibration).

### Trading agent

```bash
pip install -e ".[agent]"          # adds alpaca-py; put Alpaca paper keys in .env (see .env.example)
trading-lab agent status           # account, position, open orders, recent runs
trading-lab agent run --dry-run    # decide with real data and account, place nothing
trading-lab agent run              # place at most one order on the paper account
```

Details, safety rules and daily scheduling: [docs/AGENT.md](docs/AGENT.md).

## How the pipeline avoids look-ahead

| Risk | Guard | Test |
|---|---|---|
| Features using future bars | All features in `features.py` are causal | `test_features_do_not_use_future_rows` perturbs bars after *t* and checks features at ≤ *t* are bit-for-bit identical |
| Unknown targets labelled 0 | Target is NaN when `close[t+h]` is unknown; those rows are dropped | `test_target_is_nan_when_future_unknown` |
| Train labels overlapping the test period | Embargo of `horizon_days` rows between train and test | `test_no_train_label_reaches_into_test` |
| Trading on the same bar's close | `position_t = signal_{t-1}` | `test_position_uses_previous_signal`, `test_perfect_foresight_signal_cannot_capture_same_day_move` |
| Filling at a price already known | Default `next_open` execution: signal at close *t*, fill at open *t+1*; overnight gap belongs to the old position | `test_next_open_cannot_capture_the_overnight_gap_it_reacts_to` |
| One lucky test period | Walk-forward: retrain yearly, test each next year, 28 out-of-sample years | `test_folds_are_yearly_expanding_and_embargoed` |
| An evaluation that cannot find an edge | Walk-forward is checked on data with a planted predictive feature | `test_walk_forward_detects_a_real_edge` |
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

Daily SPY 1993-2026 (all history), 5-day horizon, XGBoost depth 3, next-open fills,
0.11% cost per position change. `trading-lab walkforward` retrains every year and tests the
following year, giving 28 out-of-sample years (1999-2026):

| Strategy | CAGR | Sharpe | Sortino | Max drawdown | Calmar | Trades/yr | Exposure |
|---|---|---|---|---|---|---|---|
| Model (long when P(up) ≥ 0.5) | 4.3% | 0.33 | 0.46 | -63.1% | 0.07 | 22.7 | 89% |
| Trend rule (close > 200-day average) | 5.5% | 0.51 | 0.70 | -30.3% | 0.18 | 6.8 | 75% |
| Buy-and-hold | 8.5% | 0.52 | 0.73 | -55.2% | 0.15 | 0 | 100% |

| Prediction quality | Value |
|---|---|
| Accuracy vs "always up" | 0.557 vs 0.578 |
| Years the model beat "always up" | 3 of 28 |
| Mean accuracy edge per year | -2.1 points (std error 0.5) |
| ROC AUC | 0.492 |
| Brier skill vs training base rate | -2.8% (worse than a constant forecast) |

**Conclusion: the model has no edge.** It is reliably *worse* than predicting "up" every day
(the edge is about 4 standard errors below zero), its probabilities carry no information
(observed up-rates are 55-60% in every probability bucket), and as a strategy it loses to
buy-and-hold with a deeper drawdown. The evaluation itself is able to find an edge when one
exists (`test_walk_forward_detects_a_real_edge`), so this is a finding about the features,
not a blind spot in the method.

The simple trend rule does not beat buy-and-hold on return either, but it halves the worst
drawdown (-30% vs -55%) at a similar Sharpe ratio, by sitting in cash through 2001-2003 and 2008.

Possible next steps: different information rather than more price indicators (volatility
regime/VIX, rates, market breadth), predicting volatility instead of direction, or using the
trend rule as the baseline any new model must beat.
