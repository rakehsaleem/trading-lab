# Trading Lab

[![CI](https://github.com/rakehsaleem/trading-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/rakehsaleem/trading-lab/actions/workflows/ci.yml)
[![License: PolyForm Noncommercial](https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.13-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-112%20offline-brightgreen?logo=pytest&logoColor=white)](tests/)
[![Code style: Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-FAB040?logo=pre-commit&logoColor=white)](.pre-commit-config.yaml)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20Linux-informational)](.github/workflows/ci.yml)

[![Broker: Alpaca](https://img.shields.io/badge/broker-Alpaca%20%28paper%29-FFD700)](https://alpaca.markets)
[![Market: US equities](https://img.shields.io/badge/market-US%20equities%20%C2%B7%20SPY-0A66C2)](#key-findings)
[![Data: free](https://img.shields.io/badge/data-Yahoo%20%C2%B7%20Alpaca%20%C2%B7%20SEC%20EDGAR-6E40C9)](docs/ARCHITECTURE.md)
[![ML: XGBoost](https://img.shields.io/badge/ML-XGBoost%20%C2%B7%20scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](src/trading_lab/model.py)
[![Research: pre-registered](https://img.shields.io/badge/research-pre--registered-success)](experiments/README.md)
[![Notifications: Telegram](https://img.shields.io/badge/alerts-Telegram-26A5E4?logo=telegram&logoColor=white)](docs/AGENT.md)
[![Not financial advice](https://img.shields.io/badge/not-financial%20advice-red)](#trading-lab)

**A test-driven quantitative research lab and paper-trading agent for US equities.**

Trading Lab answers one question with care: *does a trading idea actually beat buying and
holding the market, after costs, without look-ahead bias?* It contains three parts:

- **A leakage-safe ML pipeline** for SPY: data, causal features, a gradient-boosted model,
  realistic backtests and yearly walk-forward evaluation.
- **Four pre-registered research studies.** Each one fixes its data, rules and pass/fail
  criteria before any result is seen, and records every number with confidence intervals.
- **A trading agent** that runs a validated rule against an [Alpaca](https://alpaca.markets)
  account. It uses paper trading by default and has a kill switch, risk limits, an audit
  ledger, Telegram notifications and a report comparing live and backtest results.

> **Not financial advice.** This is a research project. Past results do not predict future
> returns, and the agent trades a paper (simulated) account unless live trading is enabled
> deliberately in three separate places.

## Key findings

| Study | Result |
|---|---|
| ML direction model (SPY, 1999-2026, 28 walk-forward years) | No edge: ROC AUC 0.49. It beat "always up" in only 3 of 28 years. |
| About 20 variations: volatility, macro, calendar and matrix-profile features, meta-labeling, alternative targets, model swaps | None beat buy-and-hold robustly. |
| Risk control: 200-day trend rule × volatility targeting | Similar Sharpe to buy-and-hold (0.54 vs 0.52), worst drawdown **−28% vs −55%**. |
| Stock selection: momentum, reversal, low volatility, XGBoost ranker (S&P 500, 2010-2026) | None beat SPY after correcting for survivorship bias. |
| Intraday SPY: overnight, momentum, breakout, gap fade (minute bars, 2016-2026) | None beat buy-and-hold, even at zero cost. |
| Company fundamentals: profitability, accruals, earnings drift (SEC EDGAR) | Built and tested; waiting on the data download. |

Negative results are results. Each study is reproducible and every number is backed by a
result file. Details: [experiments/README.md](experiments/README.md).

## Architecture

![Trading Lab system architecture: data sources, the trading_lab package, pre-registered studies with an evidence gate, and the trading agent](docs/assets/architecture.png)

The image is generated from [docs/assets/architecture.html](docs/assets/architecture.html).
More diagrams (module map, the agent's daily run, timing of a trading day, walk-forward
folds, look-ahead guards) are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Python 3.10 or newer.

```bash
git clone https://github.com/rakehsaleem/trading-lab.git
cd trading-lab
python -m venv .venv
.venv\Scripts\activate             # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt    # the package plus notebooks, research, agent and dev tools
```

Run the ML pipeline end to end (downloads SPY from Yahoo Finance):

```bash
trading-lab run --fetch            # fetch -> features -> train -> backtest
trading-lab walkforward            # 28 out-of-sample years vs buy-and-hold and the trend rule
trading-lab predict                # today's prediction from the latest completed bar
```

Try the agent without an account, using an in-memory broker:

```bash
trading-lab agent run --sim --dry-run
```

To connect a free Alpaca paper account, copy `.env.example` to `.env`, add your paper API keys
and run `trading-lab agent status`. See [docs/AGENT.md](docs/AGENT.md) for setup, Telegram
notifications and scheduling.

## Command reference

| Command | What it does |
|---|---|
| `trading-lab fetch` | Download daily bars to `data/raw/` |
| `trading-lab features` | Build the processed dataset (causal features + 5-day target) |
| `trading-lab train` | Train XGBoost on a chronological split with an embargo; save model + metadata |
| `trading-lab backtest` | Out-of-sample backtest vs buy-and-hold (next-open fills, costs) |
| `trading-lab walkforward` | Retrain every year, test the next; write `reports/` |
| `trading-lab predict` | Predict from the latest completed bar |
| `trading-lab run [--fetch]` | features → train → backtest |
| `trading-lab agent run [--dry-run] [--sim]` | One agent run: decide, check limits, place at most one order |
| `trading-lab agent status` | Account, position, open orders, recent runs |
| `trading-lab agent report [--notify]` | Actual vs backtest-expected return, fill quality, missed runs |
| `trading-lab agent kill` / `resume` | Stop / restart all trading |
| `trading-lab agent notify-test` | Test Telegram notifications (and find your chat id) |

Every command reads `config/config.yaml` if present, else
[`config/config.example.yaml`](config/config.example.yaml), which documents every setting.
`python -m trading_lab ...` works too.

## The trading agent

The agent runs once per trading day before the open. It computes a target position from
completed daily bars, checks its safety rules, and places at most one order for the opening
auction. This is the same execution the backtests assume.

The rule it trades is the one the research supports: **hold SPY while it is above its 200-day
average, sized for about 15% annual volatility.** It is a risk control, not a market-beater.
Over 1999-2026 it earned 5.3% a year against 8.4% for buy-and-hold, with half the worst
drawdown.

Safety rules:

- **Live trading is locked behind three switches.** It needs `ALPACA_PAPER=false`,
  `agent.allow_live: true` in the config, and the `--live` flag.
- **No leverage and no shorting.** It buys with cash only, even in a margin account.
- **Kill switch and limits.** A kill switch stops all orders. Daily-loss and drawdown limits
  block new buys but always allow selling.
- **Each session is traded once.** Order ids are unique per session, and a run stops if data is
  stale or orders are still open.
- **Everything is recorded.** Every run is appended to a ledger. A report compares live fills
  and returns with what the backtest expects.

Full documentation: [docs/AGENT.md](docs/AGENT.md).

## How look-ahead bias is prevented

| Risk | Guard | Test |
|---|---|---|
| Features using future bars | All features are causal | Bars after *t* are perturbed; features at ≤ *t* must not change |
| Unknown targets labelled 0 | Target is NaN when the future is unknown | `test_target_is_nan_when_future_unknown` |
| Train labels overlapping the test period | Embargo equal to the label horizon | `test_no_train_label_reaches_into_test` |
| Filling at a price already known | Signal at close *t*, fill at open *t+1*; the overnight gap belongs to the old position | `test_next_open_cannot_capture_the_overnight_gap_it_reacts_to` |
| One lucky test period | Walk-forward over 28 years; sub-period and doubled-cost checks | `test_folds_are_yearly_expanding_and_embargoed` |
| An evaluation that cannot find an edge | The walk-forward is checked on data with a planted signal | `test_walk_forward_detects_a_real_edge` |
| Train/serve mismatch | One feature module; models refuse a different feature list | `test_model_with_other_features_is_rejected` |
| Today's index members used for the past | Point-in-time S&P 500 membership | `test_membership_is_point_in_time` |
| Survivorship bias in free data | Coverage measured; bias estimated against RSP and subtracted | [stock study report](experiments/stocks/REPORT.md) |
| Financial data before it was published | Values used only from the day after their SEC filing date | `test_as_of_is_point_in_time_and_drops_stale_values` |
| Testing many ideas until one works | Pre-registered plans; robustness phase for any winner | [experiments/README.md](experiments/README.md) |

## Project structure

```
trading-lab/
├── src/trading_lab/
│   ├── cli.py, config.py, paths.py          # `trading-lab` command and configuration
│   ├── ingestion.py, data.py                # Yahoo download, OHLCV validation, CSV I/O
│   ├── features.py, split.py, model.py      # causal features, embargoed split, XGBoost
│   ├── backtest.py, baselines.py, sizing.py # execution and costs, trend rule, vol targeting
│   ├── evaluation.py, predict.py            # walk-forward, latest prediction
│   ├── research/                            # portfolio engine, S&P 500 universe, intraday and
│   │                                        # SEC data, bootstrap statistics, study models
│   └── agent/                               # strategy, broker (Alpaca + simulator), risk,
│                                            # ledger, notifications, report, CLI commands
├── experiments/                             # pre-registered studies: plans, runners, results
├── docs/                                    # ARCHITECTURE.md, AGENT.md
├── notebooks/                               # step-by-step walkthroughs with plots
├── scripts/                                 # Windows Task Scheduler wrappers for the agent
├── tests/                                   # 112 tests; no network access
├── config/config.example.yaml               # every setting, documented
└── .env.example                             # broker, Telegram and SEC credentials (template)
```

Generated data (`data/`, `models/`, `reports/`, `state/`) and secrets (`.env`) are git-ignored.

## Development

```bash
pytest                                       # 112 tests, offline and deterministic
ruff check src tests experiments
ruff format --check src tests experiments
pre-commit install                           # ruff + notebook output stripping on commit
```

GitHub Actions runs lint, a notebook-output check and the test suite on Ubuntu (Python 3.10
and 3.13) and Windows (Python 3.13) for every push and pull request.

## License

Released under the [PolyForm Noncommercial License 1.0.0](LICENSE). You may use, copy, modify
and share this code for any **non-commercial** purpose: personal study, research, hobby
projects, teaching, or use by non-profit, educational and public-research organisations.
**Commercial use is not permitted** without separate written permission from the author.
Keep the `LICENSE` file, including its `Required Notice` line, with any copy you share.

The software comes as is, without warranty. Nothing here is financial advice.
