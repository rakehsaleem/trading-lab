# Trading agent

`trading-lab agent` runs a strategy against a broker account. It uses **Alpaca paper
trading** by default, and live trading has to be enabled in three separate places.

## What it does

Once per trading day, before the market opens, it:

1. Checks the **kill switch** (`state/KILL`) and whether this session was already handled.
2. Reads the **account** (equity, cash, status) and the **market clock** from Alpaca.
3. Downloads recent **daily bars** and checks that the last completed bar is from the
   previous trading day (no stale data).
4. Runs the **strategy** to get a target weight between 0 and 100% of capital.
5. Applies the **risk rules** and works out **at most one whole-share market order**.
6. Places the order for the **opening auction** (`opg`), or with `--dry-run` only reports it.
7. Appends a **ledger record** to `state/ledger.jsonl` and sends a **notification**.

```mermaid
flowchart TD
    S[Scheduled run<br/>weekdays 08:45 ET] --> K{Kill switch on?}
    K -- yes --> H[HALTED: record + notify]
    K -- no --> I{Session already<br/>handled?}
    I -- yes --> SK[SKIPPED: record]
    I -- no --> A[Account + clock<br/>from Alpaca]
    A --> AT{Account tradable?}
    AT -- no --> H
    AT -- yes --> D[Daily bars<br/>Yahoo Finance]
    D --> F{Last bar = previous<br/>trading day?}
    F -- no --> E[ERROR: stale data]
    F -- yes --> ST[Strategy:<br/>trend x vol target]
    ST --> O{Open orders<br/>for symbol?}
    O -- yes --> B[BLOCKED]
    O -- no --> R[Risk rules:<br/>daily loss, drawdown, cash]
    R --> P[Plan one order:<br/>band, whole shares, long only]
    P -- no change --> N[NO_TRADE: record + notify]
    P -- order --> DR{--dry-run?}
    DR -- yes --> W[DRY_RUN: report only]
    DR -- no --> SUB[Submit market order<br/>opening auction]
    SUB --> L[SUBMITTED: record + notify]
```

## The current strategy and what to expect

`trend_voltarget` is the rule the improvement study found to work **as risk control**
(E1b, `TR_voltarget`). The agent holds SPY only while it closes above its 200-day average,
and sizes the position for about 15% annual volatility, never above 100%. It is computed with
the same functions as the study.

The 1999-2026 backtest (next-open fills, 0.11% cost per change):

| | Sharpe | CAGR | Max drawdown | Trades/yr | Avg. exposure |
|---|---|---|---|---|---|
| Buy and hold SPY | 0.52 | 8.4% | −55% | 0 | 100% |
| Agent rule, no band (= study) | 0.54 | 5.3% | −28% | 7.3 | 71% |
| Agent rule, 5% band (default) | 0.54 | 5.3% | −28% | 6.7 | 70% |

**It does not beat the market in returns.** It roughly halves the worst loss. It is here to
prove the plumbing safely; a strategy that aims to beat SPY has to pass the lab's tests first
(see "Next" below).

## Commands

```bash
pip install -e ".[agent]"            # once: adds alpaca-py

trading-lab agent status             # account, position, open orders, last 5 runs
trading-lab agent run --dry-run      # full run, real data and account, places nothing
trading-lab agent run                # real run on the paper account
trading-lab agent run --sim --dry-run  # no keys needed: in-memory broker
trading-lab agent kill --reason "..."  # stop all trading until resumed
trading-lab agent resume
trading-lab agent notify-test      # send a test notification (finds your Telegram chat id)
trading-lab agent report           # actual vs backtest-expected results (add --notify for Telegram)
```

Keys go in `.env` (git-ignored; template in `.env.example`). They are never printed or logged.

## Telegram notifications

Every run sends a one-line summary (decision, order or reason for no order) to Telegram.

1. In Telegram, open **@BotFather**, send `/newbot` and follow the prompts. It gives you a
   **bot token** like `123456789:AA...`.
2. Put it in `.env` as `TELEGRAM_BOT_TOKEN=...`.
3. Open your new bot in Telegram and send it `/start`.
4. Run `trading-lab agent notify-test`. It prints your **chat id**. Put it in `.env` as
   `TELEGRAM_CHAT_ID=...`.
5. Run `trading-lab agent notify-test` again. You should get a test message.

The token is a secret: it stays in `.env` and is masked in every error message. A failed
notification is printed as a warning and never stops a run.

## Safety rules

| Rule | Default | Effect |
|---|---|---|
| Paper by default | `ALPACA_PAPER=true` | Live needs `ALPACA_PAPER=false` **and** `agent.allow_live: true` **and** `--live` |
| Kill switch | `state/KILL` | No orders at all. It does not close positions: do that in Alpaca if needed |
| One run per session | ledger | A second run for the same session does nothing (unless `--force`) |
| Unique order ids | `tl-<session>-<symbol>-<side>` | Alpaca rejects a duplicate, even if the ledger were lost |
| Open orders | — | If any order for the symbol is pending, the run stops |
| Stale data | — | If the last bar is not the previous trading day, the run stops |
| No leverage | — | Buys are limited to cash (with a 2% buffer), even in a margin account |
| Long only | — | Never sells more than it holds |
| Daily loss limit | 3% | Beyond it: no buys; sells are still allowed |
| Drawdown limit | 25% from the highest recorded equity | Beyond it: no buys; sells are still allowed |
| Capital cap | `agent.capital` | Trade only part of the account (null = all of it) |
| Rebalance band | 5% of capital | Ignore smaller changes; a full exit is always allowed |

All settings are under `agent:` in `config/config.example.yaml`. Copy it to
`config/config.yaml` to change them.

## Running it every day (Windows Task Scheduler)

`scripts/agent_daily.cmd` runs `trading-lab agent run` with the venv in `.\trade` (or
`TRADING_LAB_VENV`) and appends the output to `state/agent.log`.

Schedule it for **08:45 New York time on weekdays**. That is before the opening auction:
`opg` orders are accepted until 09:28. Holidays are handled: on a non-trading day the
session is the next trading day, and running again then does nothing. In PowerShell:

```powershell
$action  = New-ScheduledTaskAction -Execute "E:\Projects\trading-lab\scripts\agent_daily.cmd"
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At 08:45
$opts    = New-ScheduledTaskSettingsSet -WakeToRun -StartWhenAvailable
Register-ScheduledTask -TaskName "trading-lab agent" -Action $action -Trigger $trigger -Settings $opts
```

The time is the PC's local time, so adjust it if the PC is not on Eastern time.
`-WakeToRun` wakes a sleeping PC, but it cannot start one that is shut down. For reliability,
use a small always-on cloud machine later.

If the scheduled run is missed and the agent runs after 09:28, it uses a `day` market order
instead. That fills straight away at the current price, which differs from the backtest.

## Paper-trading report

`trading-lab agent report` checks that the agent behaves as the backtest assumes, over the period
since its first paper run (or `--start YYYY-MM-DD`):

- **Return:** the account's actual return, the return the backtest of the same rule expects
  over the same days, and holding SPY. The **tracking gap** (actual minus expected) should stay
  near zero; a growing gap means fills, timing or sizing differ from the backtest.
- **Fills:** each fill price against that day's open. The backtest assumes the open, so the
  average should be close to 0%.
- **Plumbing:** runs by status, **missed sessions** (trading days with no completed run, for
  example because the PC was off) and recent problems.
- **Position:** shares held, their weight in the account and the last target weight.

`scripts/agent_weekly_report.cmd` sends it to Telegram. Schedule it like the daily run, for
example on Fridays at 17:00:

```powershell
$action  = New-ScheduledTaskAction -Execute "E:\Projects\trading-lab\scripts\agent_weekly_report.cmd"
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Friday -At 17:00
Register-ScheduledTask -TaskName "trading-lab weekly report" -Action $action -Trigger $trigger
```

## Before going live

1. Paper-trade for at least 2-3 months. Each week, read the report: the tracking gap, the
   fill slippage and the missed sessions should all stay small.
2. Check that each failure path has been seen and handled: a missed run, stale data, a
   holiday, the kill switch.
3. Start live with a small `agent.capital`, with Telegram notifications on so every run
   reaches you.

## Next

- **A strategy that beats SPY.** The agent only runs rules that passed the lab's robustness
  checks. So far only the risk-control rule above qualifies. Stock selection, intraday trading
  and a crash-risk overlay were tested and failed (see [experiments/README.md](../experiments/README.md)).
  The fundamentals study is the next candidate.
- **Multi-stock portfolios.** The order planner works per symbol. A strategy that holds many
  stocks would need a portfolio version that plans several orders against one capital budget.
  It is worth building only once such a strategy passes.
