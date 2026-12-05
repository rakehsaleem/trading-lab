# Stock-selection study: final report

Can a long-only portfolio of 50 S&P 500 stocks, rebalanced monthly, beat SPY? Six
strategies were tested on 2010-2026 under a protocol fixed in advance ([PLAN.md](PLAN.md)).
Every number comes from `results/*.json`. The full table is in [LEADERBOARD.md](LEADERBOARD.md)
and the run log is in [LOG.md](LOG.md).

## Bottom line

**No strategy beat SPY.** None came close enough to need the robustness phase: every one had a
lower return than SPY after the bias adjustment, in both sub-periods, with doubled costs and
with 20 or 100 stocks. None showed reliable stock-picking skill either. The best Sharpe
difference against an equal-weight portfolio of the same stocks was +0.07 (low volatility),
with an interval from −0.17 to +0.34.

## Benchmarks (2010-01-04 to 2026-12-04)

| | Sharpe | CAGR | Max drawdown |
|---|---|---|---|
| **SPY** (the target) | **0.83** | **13.7%** | −34% |
| RSP (real equal-weight S&P 500) | 0.75 | 12.4% | −39% |
| EW (equal weight of the stocks we have data for) | 0.79 | 13.4% | −40% |

- **Survivorship bias, measured:** EW beat RSP by **+1.0% a year** (+1.6% in 2010-2017,
  +0.4% in 2018-2026). That is the uplift from missing the companies that later
  disappeared. It is subtracted from every strategy before comparing with SPY.
- **The period favoured big companies:** SPY (weighted by company size) beat the real
  equal-weight index by 1.3% a year. Any portfolio that holds 50 stocks in equal amounts starts
  at that disadvantage. This is a key reason the bar was hard to clear.

## Results

| ID | Strategy | Sharpe | CAGR | CAGR bias-adj. | Max DD | Turnover/yr | ΔSharpe vs EW [90%] | Beats SPY |
|---|---|---|---|---|---|---|---|---|
| S1 | Momentum 12-1 | 0.67 | 13.2% | 12.2% | −37% | 7.3 | −0.12 [−0.36, +0.09] | no |
| S2 | 1-month reversal | 0.53 | 10.4% | 9.5% | −52% | 20.6 | −0.27 [−0.42, −0.12] | no |
| S3 | Low volatility | **0.86** | 11.4% | 10.5% | −36% | 2.4 | +0.07 [−0.17, +0.34] | no |
| S4 | Momentum + low volatility | 0.79 | 11.4% | 10.4% | −35% | 6.0 | +0.00 [−0.21, +0.23] | no |
| S5 | Momentum + SPY trend filter | 0.44 | 6.7% | 5.7% | −31% | 7.3 | −0.35 [−0.69, −0.02] | no |
| S6 | XGBoost ranker (13 features) | 0.58 | 10.9% | 10.0% | −49% | 16.7 | −0.21 [−0.33, −0.11] | no |

Each strategy beat SPY in 7 of the 17 calendar years at most (S5: 4).

What each line says:

- **Momentum (S1)** came closest in returns (12.2% after the bias adjustment vs 13.7%). It had
  strong years (2013 +40%, 2019 +24%) but no consistent edge.
- **Low volatility (S3)** is the only strategy with a better Sharpe than SPY (0.86 vs 0.83),
  because it takes less risk. Its return is 3.2% a year lower, so it does not meet the goal.
- **Reversal (S2)** and the **ML ranker (S6)** were significantly *worse* than holding all
  the stocks equally. Their high turnover (17-21 times a year) costs money and buys nothing.
- **The ML ranker found no signal.** Its predictions correlated with next month's returns at
  0.003 (t = 0.4, positive in 49% of months), across 203 out-of-sample months with up to
  111,000 training rows. This repeats the first study's finding: price-derived features do
  not predict returns, whether for SPY's direction or for the order of stocks.
- **The trend filter (S5)** hurt most. It went to cash after the dips of late 2018, 2022 and
  2026, and missed the quick rebounds (2019: 0% vs momentum's +24%; 2023: −4% vs +11%).

## Robustness (Phase C)

Bias-adjusted CAGR minus SPY's CAGR (all negative):

| | Doubled costs | 20 stocks | 100 stocks | 2010-2017 | 2018-2026 |
|---|---|---|---|---|---|
| S1 | −2.1% | −1.8% | −1.6% | −1.4% | −1.5% |
| S2 | −6.4% | −6.6% | −3.1% | −1.3% | −6.7% |
| S3 | −3.4% | −3.5% | −2.7% | −0.9% | −5.3% |
| S4 | −3.8% | −3.4% | −2.7% | −0.6% | −5.5% |
| S5 | −8.6% | −8.7% | −7.3% | −3.7% | −11.5% |
| S6 | −5.4% | −3.3% | −3.5% | −2.1% | −5.0% |

## Caveats

- **Free data:** about a third of 2010's index members are missing, and the correction
  assumes each strategy gains from the gap as much as EW does. The conclusion does not hinge
  on it: even *without* the correction, no strategy beat SPY's 13.7% (best: S1, 13.2%).
- **One market, one period:** large US stocks, 2010-2026, a period dominated by a few
  mega-caps. The same factors have done better in other periods and markets.
- **Seven strategies tested.** With no pass, multiple testing does not change the conclusion.

## What this means for the agent

1. **For a long-only US investor in this period, SPY was very hard to beat** with any
   price-based rule or model. The agent's core holding should be SPY (or SPY with the risk
   control from study 1), not a stock picker built on these signals.
2. **Price data has now been tested thoroughly in two studies** (daily timing and monthly stock
   selection, rules and machine learning). Neither found an edge. A new attempt needs
   **different information**, not another model on the same prices.
3. **The most promising free source is company fundamentals from SEC EDGAR.** The SEC's
   XBRL "company facts" data (free, from about 2009, with filing dates for point-in-time
   use) supports quality and profitability measures, and earnings-announcement drift (the
   price reaction around 10-Q/10-K filings). These are among the best-documented effects
   that do not come from prices, and they would be a new, pre-registered study.
