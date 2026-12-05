# Stock-selection study: plan, protocol and status

Started 2026-12-05 on branch `exp/stock-selection` (built on `feat/paper-agent`).

**Goal:** find a long-only stock portfolio that **beats SPY** after costs and after correcting
for the bias in free data, so the trading agent can run it. The first study showed that
timing SPY itself does not work; this one tests **which stocks to hold** instead.

**If you are resuming after a crash:** read the Status list below and `LOG.md`, then run
`python experiments/stocks/run.py --all`. It skips every experiment that already has a result
file and continues with the rest.

## Data (fixed before any strategy was run)

- **Universe:** S&P 500 members on each date (point-in-time), from the free dataset at
  github.com/fja05680/sp500. Members that later ended under that symbol (marked `-YYYYMM`
  in the source) are never matched to today's symbol, and post-2019 renames use a
  hand-checked list (`KNOWN_RENAMES` in `src/trading_lab/research/universe.py`).
- **Prices:** Yahoo Finance daily open/close/volume, split- and dividend-adjusted, frozen once
  in `data/stocks/` (git-ignored; file hashes are saved in every result).
- **The known flaw (survivorship bias):** Yahoo has no prices for most companies that were
  acquired, went bankrupt or were delisted. The share of index members we have prices for,
  per year (measured before any strategy was run):

  | 2000 | 2005 | 2010 | 2013 | 2015 | 2018 | 2020 | 2022 | 2024 | 2026 |
  |---|---|---|---|---|---|---|---|---|---|
  | 49% | 56% | 68% | 75% | 78% | 86% | 92% | 95% | 98% | 100% |

  The missing companies are, on average, the ones that did badly or were bought out, so
  results on the remaining ones look too good. The study handles this in three ways:
  1. **The test period starts in 2010** (coverage ≥ 68%), and the most reliable sub-period
     (2018-2026, coverage ≥ 86%) is checked separately.
  2. **Selection skill is measured against an equal-weight portfolio of the same available
     stocks (EW).** EW suffers from the same bias, so the difference is mostly bias-free.
  3. **The bias is measured directly:** RSP, the real equal-weight S&P 500 ETF, holds all
     members, including the ones that later disappeared. The daily return gap
     `EW - RSP` is the estimated bias. Before a strategy is compared with SPY, this gap is
     subtracted from its daily returns ("bias-adjusted" returns).

## Protocol

- **Test period:** signals from 2009-12-31; returns reported from **2010-01-04** to the last
  bar (2026-12-04). Sub-periods: 2010-2017 and 2018-2026.
- **Rebalance:** monthly. Signals use closes up to the last trading day of each month; trades
  happen at the **next day's open** (as in the first study and the agent). Holdings drift
  with prices between rebalances. Uninvested money earns 0%.
- **Portfolio:** long only, **50 stocks, equal weight**, no leverage.
- **Eligible stock on a signal date:** an index member on that date, priced on that date, and
  with at least 273 days of prices (for the 12-month signals).
- **Costs:** 0.10% of the traded value (one way), on every rebalance. Doubled (0.20%) in the
  robustness checks.
- **Bad ticks:** a daily stock move above +300% or below -95% is treated as missing.
- **Uncertainty:** the stationary block bootstrap from the first study (block 20 days, 2,000
  resamples, seed 0) gives a 90% interval for each Sharpe difference.
- **No tuning on test data.** Every number above, every strategy below and the model's
  settings are fixed now. Other portfolio sizes (20, 100) are only reported as robustness.

## Benchmarks

| ID | What |
|---|---|
| SPY | Buy and hold SPY (the market; what the strategy must beat) |
| RSP | Buy and hold RSP (real equal-weight S&P 500, no survivorship bias) |
| EW | Equal weight of all eligible available stocks, monthly (same bias as the strategies) |

## Strategies

| ID | Name | Holds the 50 eligible stocks with the highest ... |
|---|---|---|
| S1 | Momentum | return from 12 months ago to 1 month ago |
| S2 | Short-term reversal | loss over the last month (biggest recent losers) |
| S3 | Low volatility | calm: lowest 252-day volatility of daily returns |
| S4 | Momentum + low volatility | average of the S1 and S3 percentile ranks |
| S5 | Momentum with trend filter | S1, but all cash when SPY closes below its 200-day average on the signal date |
| S6 | Machine-learning ranker | XGBoost prediction of next-month return rank (below) |

**S6 model (fixed now):** 13 features, each turned into a 0-1 percentile rank across stocks
on each date: returns over 5, 21, 63, 126 and 252 days; 12-1 momentum; volatility over 21, 63
and 252 days; distance below the 52-week high; 252-day beta to SPY; 21/252-day volume ratio;
log of 63-day average dollar volume. Target: the percentile rank of the next month's return.
XGBoost regressor, depth 3, 200 trees, learning rate 0.05, subsample 0.8, seed 0. Trained on
month-end snapshots from 2000 onward, expanding window, retrained every January. A training
row is used only if its target month ended before the first test month (embargo).

## Verdicts (decided in advance)

1. **Selection skill (vs EW):** "skill" if the Sharpe difference vs EW has a 90% interval
   above 0; "possible" if the point estimate is above 0; otherwise "none".
2. **Beats the market (vs SPY, bias-adjusted):** the bias-adjusted Sharpe minus SPY's Sharpe
   has a 90% interval above 0, **and** the bias-adjusted CAGR is above SPY's CAGR.
3. **Robust (Phase C):** for anything passing 2: the bias-adjusted Sharpe and CAGR stay above
   SPY's in both sub-periods, with doubled costs, and with 20 and 100 stocks.

Only a strategy that passes 3 is a candidate for the agent, and then first on paper.

**Caveat, set out in advance:** the bias adjustment assumes each strategy is helped by the
missing data as much as EW is. That is optimistic for **S2 (reversal)**, which buys recent
losers: the stocks most likely to have gone bankrupt and to be missing. An S2 pass would
need confirmation on survivorship-free data before any money is used. About 7 strategies
are tested, so one pass at the 90% level could be chance; that is what the robustness
phase is for.

## Status

**Study complete (2026-12-05).** No strategy beat SPY. Conclusions: [REPORT.md](REPORT.md).

- [x] Framework: universe, portfolio engine, tests, data snapshot
- [x] Benchmarks: SPY, RSP, EW and the bias estimate
- [x] S1-S5 rule-based strategies
- [x] S6 machine-learning ranker
- [x] Phase C robustness (run for all strategies; none had passed verdict 2)
- [x] Report (`experiments/stocks/REPORT.md`)
