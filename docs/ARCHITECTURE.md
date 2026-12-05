# Architecture

How Trading Lab is put together: where data comes from, how the pipeline, the research studies
and the trading agent fit together, and where look-ahead bias is blocked. The diagrams render
on GitHub.

![System architecture](assets/architecture.png)

## 1. System overview

Three layers share one package. The **core pipeline** builds and evaluates a model on SPY.
The **research toolkit** runs larger, pre-registered studies. The **trading agent** runs only
rules that passed those studies against a broker account.

```mermaid
flowchart LR
    subgraph SRC["Data sources"]
        YF[("Yahoo Finance<br/>daily bars")]
        SPX[("fja05680/sp500<br/>index membership")]
        ALP[("Alpaca<br/>minute bars")]
        SEC[("SEC EDGAR<br/>XBRL + filings")]
    end

    subgraph PKG["src/trading_lab"]
        CORE["Core pipeline<br/>features · model · backtest<br/>walk-forward · predict"]
        RES["research/<br/>portfolio engine · universe<br/>intraday · fundamentals · harness"]
        AGENT["agent/<br/>strategy · runner · broker<br/>ledger · notify · report"]
    end

    STUDIES["experiments/<br/>PLAN → run → results → REPORT"]
    BROKER[("Alpaca account<br/>paper by default")]
    TG(["Telegram"])

    YF --> CORE
    YF & SPX & ALP & SEC --> RES
    CORE --> RES --> STUDIES
    STUDIES -- "only rules that pass" --> AGENT
    YF --> AGENT
    AGENT <--> BROKER
    AGENT --> TG
```

| Source | Used for | Access |
|---|---|---|
| Yahoo Finance (`yfinance`) | Daily SPY and stock bars; official open/close | Free, no key |
| [fja05680/sp500](https://github.com/fja05680/sp500) | S&P 500 members on every date since 1996 | Free |
| Alpaca market data | SPY minute bars since 2016 (consolidated feed) | Free paper account keys |
| Alpaca trading API | Account, orders, positions, portfolio history | Free paper account keys |
| SEC EDGAR | Company accounts (XBRL) and earnings-release dates (8-K item 2.02) | Free; a contact email in the User-Agent |

## 2. Module map

Arrows point from a module to the modules it uses. `cli.py` is the entry point for every
command; the study runners in `experiments/` are the entry points for research.

```mermaid
flowchart TD
    cli["cli.py"]

    subgraph core["Core"]
        config["config.py"]
        paths["paths.py"]
        ingestion["ingestion.py"]
        data["data.py"]
        features["features.py"]
        split["split.py"]
        model["model.py"]
        backtest["backtest.py"]
        baselines["baselines.py"]
        sizing["sizing.py"]
        evaluation["evaluation.py"]
        predict["predict.py"]
    end

    subgraph research["research/"]
        harness["harness.py<br/>walk-forward, bootstrap"]
        portfolio["portfolio.py<br/>multi-stock engine"]
        universe["universe.py<br/>point-in-time S&P 500"]
        intraday["intraday.py"]
        fundamentals["fundamentals.py"]
        rmodels["models.py · extra_features.py<br/>targets_sizing.py · study_data.py"]
    end

    subgraph agent["agent/"]
        commands["commands.py"]
        runner["runner.py"]
        strategy["strategy.py"]
        broker["broker.py<br/>Alpaca + simulator"]
        ledger["ledger.py"]
        notify["notify.py"]
        report["report.py"]
    end

    cli --> config & ingestion & data & features & model & backtest & evaluation & predict & commands
    ingestion --> data
    model --> features & split
    evaluation --> backtest & baselines & model
    commands --> runner & broker & ledger & notify & report
    runner --> strategy & broker & ledger & notify & ingestion
    strategy --> baselines & sizing
    report --> backtest & strategy
    harness --> backtest & evaluation
    universe & intraday & fundamentals --> paths
    intraday & fundamentals -. "credentials" .-> agent
    rmodels --> sizing & ingestion
```

`features.py` is shared by training, backtesting, walk-forward and prediction. `sizing.py` and
`baselines.py` are shared by the studies and the agent. As a result, the rule the agent trades
is computed by exactly the code that was tested.

## 3. Core pipeline

Each `trading-lab` command reads files written by the one before it, so any step can be re-run
on its own.

```mermaid
flowchart LR
    YF[("Yahoo Finance")] --> F["fetch"] --> RAW[/"data/raw/"/]
    RAW --> FE["features"] --> PROC[/"data/processed/"/]
    PROC --> T["train"] --> MOD[/"models/<br/>model + metadata"/]
    PROC & MOD --> B["backtest"]
    PROC --> W["walkforward"] --> REP[/"reports/"/]
    MOD --> P["predict"] --> OUT(["P(up in 5 days)"])
```

```mermaid
flowchart TD
    A["Download daily history"] --> V{"Validate OHLCV"}
    V -- "fails" --> X(["stop with an error"])
    V -- "ok" --> C["11 causal, scale-free features<br/>returns, RSI, EMA ratios, ATR, volatility"]
    C --> TG["Target: up in 5 days?<br/>NaN when the future is unknown"]
    TG --> SP["Chronological split<br/>train · 5-row embargo · test"]
    SP --> FIT["XGBoost, depth 3"] --> SAVE["Save model + feature list + metrics"]
    TG --> WF["Walk-forward: retrain each year, test the next"]
```

## 4. Research workflow

Every study follows the same discipline, so a result cannot be tuned after the fact and an
interrupted run can resume.

```mermaid
flowchart LR
    PLAN["PLAN.md<br/>data, rules, costs, verdicts<br/>committed first"] --> SNAP["Freeze data snapshot<br/>(hashes recorded)"]
    SNAP --> RUN["run.py --all<br/>skips finished experiments"]
    RUN --> RES[/"results/ID.json<br/>results/daily/ID.csv.gz"/]
    RUN --> LOG[/"LOG.md · LEADERBOARD.md"/]
    RES --> C["Robustness phase<br/>sub-periods · doubled costs · sizes"]
    C --> REP["REPORT.md"]
    REP -- "passes everything" --> AG["candidate for the agent<br/>(paper first)"]
```

The multi-stock engine (`portfolio.py`) uses the same execution model as the single-asset
backtest: signals at the month-end close, trades at the next open, holdings drifting with prices
between rebalances, and costs on traded value. On a single stock it reproduces the single-asset
backtest exactly (`test_single_stock_matches_the_validated_backtest`).

## 5. The agent's daily run

Scheduled for 08:45 New York time on weekdays (Windows Task Scheduler,
`scripts/agent_daily.cmd`).

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant A as Agent
    participant L as Ledger (state/)
    participant Y as Yahoo Finance
    participant B as Alpaca
    participant T as Telegram

    S->>A: trading-lab agent run
    A->>L: kill switch on? session already handled?
    A->>B: market clock, account status
    A->>Y: recent daily bars
    A->>A: last bar = previous trading day? (else stop: stale data)
    A->>A: target weight = trend × volatility target
    A->>B: open orders for the symbol? (else stop)
    A->>A: risk limits, cash-only sizing, rebalance band
    A->>B: one market order for the opening auction (or none)
    A->>L: append the run record
    A->>T: one-line summary
```

`trading-lab agent report` compares the account's actual return with the backtest of the same
rule over the same days. It also checks fills against the open and lists missed sessions.
Flowchart and safety rules: [AGENT.md](AGENT.md).

## 6. Timing of one trading day

No decision may use information from after the moment it is made. With the default
`next_open` execution:

```mermaid
sequenceDiagram
    participant M as Market
    participant L as Trading Lab
    participant A as Account

    Note over M: Day t, 16:00 close
    M->>L: completed bar t
    L->>L: features from bars ≤ t, then the signal
    Note over M: Day t+1, 09:30 open
    L->>A: change position at the opening price (pay costs if it changes)
    Note over A: overnight move t → t+1 open belongs to the OLD position
    Note over A: open → close move of t+1 belongs to the NEW position
```

## 7. Walk-forward evaluation

Each year is predicted by a model trained only on earlier years, and the rows whose labels reach
into the test year are dropped (embargo).

```mermaid
gantt
    dateFormat YYYY-MM-DD
    axisFormat %Y
    section Fold 1999
    train            :done, 1993-06-01, 1998-12-20
    test             :crit, 1999-01-01, 1999-12-31
    section Fold 2000
    train            :done, 1993-06-01, 1999-12-20
    test             :crit, 2000-01-01, 2000-12-31
    section ...
    one fold per year:active, 2001-01-01, 2025-12-31
    section Fold 2026
    train            :done, 1993-06-01, 2025-12-20
    test             :crit, 2026-01-01, 2026-11-30
```

## 8. Where look-ahead and selection bias are blocked

```mermaid
flowchart LR
    subgraph Data
        G1["Features use bars ≤ t"]
        G2["Target NaN when future unknown"]
        G3["Point-in-time index membership"]
        G4["SEC values from the day after filing"]
        G5["Survivorship bias measured and subtracted"]
    end
    subgraph Evaluation
        G6["Chronological split + embargo"]
        G7["Walk-forward: never sees its test year"]
        G8["Pre-registered plans + robustness phase"]
    end
    subgraph Trading
        G9["Signal at close t, fill at open t+1"]
        G10["Costs on every position change"]
        G11["Agent: same code as the backtest"]
    end
    Data --> Evaluation --> Trading
```

Each guard has a test. Several tests reintroduce the mistake on purpose and check that it is
caught. The README lists them.

## 9. Configuration and secrets

Settings come from `config/config.yaml` if it exists, otherwise `config/config.example.yaml`,
merged over the defaults in `src/trading_lab/config.py`.

| Section | Keys | Used by |
|---|---|---|
| `trading` | `symbol`, `lookback_days` | all commands |
| `features` | `horizon_days` | features, embargo |
| `model` | `n_estimators`, `learning_rate`, `max_depth`, `random_state`, `train_ratio` | train, walkforward |
| `backtest` | `commission_rate`, `slippage`, `execution` | backtest, walkforward |
| `evaluation` | `min_train_years`, `first_test_year`, `trend_window` | walkforward |
| `agent` | `trend_window`, `target_vol`, `capital`, `rebalance_band`, `max_daily_loss`, `max_drawdown`, `allow_live`, ... | agent |

Credentials live only in the git-ignored `.env` (template: `.env.example`): Alpaca keys,
Telegram bot token and chat id, and the SEC contact string. They are never printed or written
to the ledger.
