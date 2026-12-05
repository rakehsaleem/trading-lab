# Intraday study: plan, protocol and status

Started 2026-12-05 on branch `exp/intraday` (built on `exp/stock-selection`).

**Goal:** test whether trading SPY *within the day* (or only overnight) beats buying and holding
it. Trading during the day was one of the project's goals for the agent. The two earlier studies
used daily and monthly data only.

**If you are resuming after a crash:** read the Status list and `LOG.md`, then run
`python experiments/intraday/run.py --all` (it skips finished experiments).

## Data (fixed before any strategy was run)

- SPY minute bars and daily bars from **Alpaca's free plan, consolidated (SIP) feed**,
  adjusted for splits and dividends, **2016-01-04 to 2026-12-04**, plus the exchange
  calendar (session times, including half days). Frozen once in `data/intraday/`
  (git-ignored; hashes in every result).
- Only regular-session minutes are used.
- **Fill prices:** "open" and "close" are the official daily open and close. These are the
  opening and closing auctions, which market-on-open and market-on-close orders receive.
  A fill during the day is the open of the minute bar at that moment.

**Data note (2026-12-05, found while checking the data, before any strategy was run):**
Alpaca's *daily* bars do not give the official close on some days. Their close appears to
include after-hours trades: on 2020-03-12 it was 232.07 against the official 225.60 (Yahoo,
adjusted), and 173 sessions differ by more than 0.05%. Their opens match. The official daily
open and close therefore come from the Yahoo SPY snapshot of the first study
(`data/study/SPY.csv`). Alpaca minute bars are used only for fills during the day. The two
sources also adjust for dividends differently: an offset of up to -0.95% (2016) that shrinks
to zero by mid-2018 and is constant within each day. Each day's minute prices are therefore
rescaled so the first minute equals the official open, which leaves every move within the day
unchanged.

## Protocol

- **Long or flat only, no leverage.** Each strategy's return for a session is the return of
  its trades that session. 0 when it does not trade.
- **Costs:** 0.02% of the traded value per side (each buy and each sell), on top of the fill
  prices. Robustness: doubled, 0.04%. For SPY this is conservative (auction fills, spread
  about 0.2 basis points).
- **Benchmark:** buy and hold SPY over the same sessions (close to close, dividends included
  through the adjusted prices).
- **Uncertainty:** the same stationary block bootstrap as before (block 20 days, 2,000
  resamples, seed 0, 90% interval) for each Sharpe difference vs buy and hold.
- **Sub-periods:** 2016-2020 and 2021-2026.
- **No tuning:** the windows (30 minutes), thresholds (gap of -0.5%) and costs are fixed now.

## Strategies

| ID | Name | Rule |
|---|---|---|
| I1 | Overnight | Buy at the close, sell at the next open (every session) |
| I2 | Daytime | Buy at the open, sell at the close (every session); the counterpart of I1 |
| I3 | Intraday momentum | If SPY rose from the previous close to 30 minutes after the open, buy 30 minutes before the close and sell at the close (Gao, Han, Li and Zhou, 2018) |
| I4 | Opening-range breakout | Buy when the price first rises above the first 30 minutes' high (buy-stop at that high); sell at the close |
| I5 | Gap-down fade | If SPY opens more than 0.5% below the previous close, buy at the open and sell at the close |
| I6 | Overnight + intraday momentum | I1 and I3 together (their holding times do not overlap) |

## Verdicts (decided in advance)

1. **Beats the market:** the Sharpe difference vs buy and hold has a 90% interval above 0,
   **and** the CAGR is above buy and hold's.
2. **Risk-adjusted edge only:** the Sharpe interval is above 0 but the CAGR is lower. Without
   leverage this does not meet the goal; it is recorded because it would be the only kind
   of intraday edge worth a second look.
3. **Robust:** for anything meeting 1: it still meets the CAGR test, with a positive Sharpe
   difference, in both sub-periods and with doubled costs.

Also reported: share of sessions traded, average gross return per trade (basis points), and
the cost per side at which the strategy would earn nothing (break-even cost).

## Status

**Study complete (2026-12-05).** No intraday strategy beat buy and hold, even at zero cost.
Conclusions: [REPORT.md](REPORT.md).

- [x] Framework: data download, loaders, strategies, tests
- [x] I1-I6 and benchmark
- [x] Robustness (run for all; none met verdict 1)
- [x] Report (`experiments/intraday/REPORT.md`)
