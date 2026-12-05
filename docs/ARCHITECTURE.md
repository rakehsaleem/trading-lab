# Architecture

How Trading Lab runs, from downloading prices to a prediction. The diagrams render on GitHub.

## 1. The pipeline at a glance

Each box on the left is a `trading-lab` command. Each command reads files written by the one
before it, so any step can be re-run on its own.

```mermaid
flowchart LR
    YF[("Yahoo Finance<br/>daily SPY bars")]

    subgraph CLI["trading-lab commands"]
        direction TB
        F["fetch"]
        FE["features"]
        T["train"]
        B["backtest"]
        W["walkforward"]
        P["predict"]
    end

    RAW[/"data/raw/<br/>SPY_D1_timestamp.csv"/]
    PROC[/"data/processed/<br/>spy_featured.csv"/]
    MOD[/"models/<br/>xgboost_spy_v1.json<br/>+ .meta.json"/]
    REP[/"reports/<br/>walkforward_*.csv, .json"/]
    OUT(["P(up in 5 days)<br/>UP / DOWN"])

    YF --> F --> RAW
    RAW --> FE --> PROC
    PROC --> T --> MOD
    PROC --> B
    MOD --> B
    PROC --> W --> REP
    YF --> P
    MOD --> P --> OUT
```

| Command | Reads | Writes | Module |
|---|---|---|---|
| `fetch` | Yahoo Finance | `data/raw/<SYMBOL>_D1_<timestamp>.csv` | `ingestion.py`, `data.py` |
| `features` | newest raw file | `data/processed/<symbol>_featured.csv` | `features.py` |
| `train` | processed file | `models/<name>.json` + `.meta.json` | `split.py`, `model.py` |
| `backtest` | processed file + model | console (`--save-csv` for the daily frame) | `backtest.py` |
| `walkforward` | processed file | `reports/walkforward_*.csv`, `walkforward_summary.json` | `evaluation.py`, `baselines.py` |
| `predict` | Yahoo Finance (or `--offline`: raw file) + model | console | `predict.py` |
| `run` | runs `fetch`* → `features` → `train` → `backtest` | all of the above | `cli.py` |

\* only with `--fetch`.

## 2. What happens inside each step

```mermaid
flowchart TD
    A["Download full daily history<br/>(split/dividend adjusted)"] --> V{"Validate OHLCV<br/>sorted, unique dates,<br/>prices > 0, no gaps in values"}
    V -- "fails" --> X(["stop with an error"])
    V -- "ok" --> S["Save timestamped CSV"]

    S --> C["Compute 11 causal features<br/>returns, RSI, EMA ratios,<br/>ATR %, range, volume ratio, volatility"]
    C --> TG["Add target<br/>1 if close in 5 days > today's close<br/>NaN when the future is unknown"]
    TG --> D["Drop 100 warm-up rows<br/>and rows without a target"]

    D --> SP["Split by time<br/>first 80% train · 5-row embargo · last 20% test"]
    SP --> FIT["Fit XGBoost<br/>(100 trees, depth 3)"]
    FIT --> EV["Evaluate vs 'always up'<br/>accuracy, ROC AUC"]
    EV --> SAVE["Save model + metadata<br/>(feature list, periods, metrics)"]

    SAVE --> BT["Backtest the test 20%<br/>long when P(up) ≥ 0.5, else cash"]
    D --> WF["Walk-forward<br/>retrain each year, test the next"]
    SAVE --> PR["Predict latest completed bar"]
```

## 3. Module map

`cli.py` is the only entry point. Arrows point from a module to the modules it imports.

```mermaid
flowchart TD
    cli["cli.py<br/>commands"]
    config["config.py<br/>Settings"]
    paths["paths.py<br/>project root, folders"]
    ingestion["ingestion.py<br/>Yahoo download, partial bar"]
    data["data.py<br/>validate, CSV I/O"]
    features["features.py<br/>features + target"]
    split["split.py<br/>split + embargo"]
    model["model.py<br/>train, save, load"]
    backtest["backtest.py<br/>execution, metrics"]
    baselines["baselines.py<br/>trend rule, always long"]
    evaluation["evaluation.py<br/>walk-forward, calibration"]
    predict["predict.py<br/>latest prediction"]

    cli --> config & data & ingestion & features & model & backtest & evaluation & predict
    config --> paths
    data --> paths
    ingestion --> data
    model --> features & split & paths
    backtest --> features & split
    evaluation --> backtest & baselines & features & model
    predict --> features
```

`features.py` is shared by training, backtesting, walk-forward and prediction, so the model
always sees features computed by the same code.

## 4. Timing of one trading day

Nothing may use information from after the moment a decision is made. With the default
`next_open` execution:

```mermaid
sequenceDiagram
    participant M as Market
    participant L as Trading Lab
    participant A as Account

    Note over M: Day t, 16:00 close
    M->>L: completed bar t (open, high, low, close, volume)
    L->>L: features from bars ≤ t, then P(close at t+5 > close at t)
    L->>L: signal = 1 if P ≥ 0.5 else 0
    Note over M: Day t+1, 09:30 open
    L->>A: change position at the open price (pay 0.11% if it changes)
    Note over A: overnight move t → t+1 open belongs to the OLD position
    Note over A: open → close move of t+1 belongs to the NEW position
```

The optional `close` execution trades at the close of day *t* instead. It is optimistic: it
assumes the signal can be computed and filled at the exact closing price.

## 5. How walk-forward evaluation works

Each year is predicted by a model trained only on earlier years. The training window grows
every year, and the 5 rows before each test year are dropped (their 5-day labels reach into
the test year).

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
    section Fold 2001
    train            :done, 1993-06-01, 2000-12-20
    test             :crit, 2001-01-01, 2001-12-31
    section ...
    one fold per year:active, 2002-01-01, 2025-12-31
    section Fold 2026
    train            :done, 1993-06-01, 2025-12-20
    test             :crit, 2026-01-01, 2026-11-30
```

The test years are stitched into one out-of-sample record (1999–2026) and three strategies are
simulated on it with the same execution and costs:

| Strategy | Long when |
|---|---|
| `model` | the model's P(up) ≥ 0.5 |
| `trend_sma200` | close > its 200-day moving average |
| `buy_hold` | always |

## 6. Where look-ahead is prevented

```mermaid
flowchart LR
    subgraph Data
        G1["Features use bars ≤ t only"]
        G2["Target NaN when future unknown"]
    end
    subgraph Training
        G3["Chronological split"]
        G4["Embargo = horizon"]
        G5["Walk-forward: model never sees its test year"]
    end
    subgraph Trading
        G6["Position on day t = signal of day t-1"]
        G7["Fill at next open, costs per change"]
    end
    subgraph Serving
        G8["Same feature code as training"]
        G9["Partial intraday bar dropped"]
        G10["Model refuses a different feature list"]
    end
    Data --> Training --> Trading
    Data --> Serving
```

Each guard has a test in `tests/`. Several tests reintroduce the mistake on purpose and check
that it is caught; see the table in the README.

## 7. Configuration

Every command reads `config/config.yaml` if it exists, otherwise `config/config.example.yaml`,
merged over the defaults in `src/trading_lab/config.py`.

| Section | Keys | Used by |
|---|---|---|
| `trading` | `symbol`, `lookback_days` | fetch, all file names |
| `features` | `horizon_days` | features (target), embargo, prediction text |
| `model` | `n_estimators`, `learning_rate`, `max_depth`, `random_state`, `train_ratio` | train, walkforward |
| `backtest` | `commission_rate`, `slippage`, `execution` | backtest, walkforward |
| `evaluation` | `min_train_years`, `first_test_year`, `trend_window` | walkforward |
