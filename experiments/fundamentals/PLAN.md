# Fundamentals study: plan, protocol and status

Written 2026-12-05 on branch `exp/fundamentals` (built on `exp/stock-selection`), before any
fundamental data was downloaded.

**Goal:** the first three studies found no edge in price data (daily timing, stock selection,
intraday). This study tests **information that is not in prices**: company accounts and
earnings releases filed with the SEC. It asks whether a 50-stock portfolio chosen on that
information beats SPY.

**If you are resuming:** read the Status list and `LOG.md`. Download the data with
`python experiments/fundamentals/run.py --download` (needs `SEC_USER_AGENT`, see below), then
run `python experiments/fundamentals/run.py --all` (resumable).

## Data

- **Universe and prices:** exactly those of the stock-selection study (point-in-time S&P 500,
  Yahoo prices in `data/stocks/`), with the same survivorship-bias handling.
- **Fundamentals:** SEC XBRL "company concept" data for these us-gaap items: Assets,
  NetIncomeLoss, NetCashProvidedByUsedInOperatingActivities, GrossProfit, Revenues,
  RevenueFromContractWithCustomerExcludingAssessedTax, SalesRevenueNet, CostOfRevenue,
  CostOfGoodsAndServicesSold, CostOfGoodsSold. Only full fiscal years are used, and only the
  first filing for each year (restatements are ignored).
- **Earnings releases:** SEC filing lists; an 8-K with item 2.02 is an earnings release. One
  accepted after 16:00 New York time (or on a non-trading day) affects the next trading day.
- **Access:** the SEC requires automated clients to give a contact email in the User-Agent.
  The download runs only when `SEC_USER_AGENT` (e.g. `"Name you@example.com"`) is set in
  `.env`. All files are cached in `data/fundamentals/` (git-ignored) and hashed in every result.
- **Point-in-time rule:** an annual figure is usable from the trading day **after** the last of
  its inputs was filed, and is dropped when its fiscal year ended more than 550 days before
  the signal date.

## Factors (each a score; higher = more attractive)

| Score | Definition |
|---|---|
| Gross profitability | (gross profit, or revenue minus cost of revenue) / total assets |
| Return on assets | net income / total assets |
| Low accruals | −(net income − operating cash flow) / total assets |
| Low asset growth | −(total assets / total assets a year earlier − 1) |
| Earnings reaction | stock return minus SPY return over the 3 trading days around the latest earnings release (day before to day after), if that window ended within the last 63 trading days |

## Protocol

As in the stock-selection study, except that the test period starts later because XBRL
data only begins in 2009-2011:

- **Test period:** signals from 2011-12-30; returns from **2012-01-03** to 2026-12-04.
  Sub-periods: 2012-2018 and 2019-2026.
- Monthly rebalance; signals at the last close of the month; trades at the next open;
  50 stocks, equal weight, long only; 0.10% cost per traded value (doubled in robustness);
  eligible = index member, priced, 273 days of history, **and the strategy's score available**.
- Same bootstrap (block 20, 2,000 resamples, seed 0, 90%).

## Strategies

| ID | Holds the 50 eligible stocks with the highest ... |
|---|---|
| F1 | gross profitability |
| F2 | return on assets |
| F3 | low accruals |
| F4 | low asset growth |
| F5 | quality: average percentile rank of F1, F2 and F3 (at least two available) |
| F6 | earnings reaction (post-earnings drift) |
| F7 | multi-factor: average percentile rank of quality (F5), earnings reaction (F6) and 12-1 momentum (stock study S1), at least two available |

## Benchmarks

SPY, RSP and EW as in the stock study, plus **EW-F**: equal weight of all eligible stocks
that have at least one fundamental score. EW-F is the fair comparison for selection skill,
because stocks without SEC data cannot be picked.

## Verdicts (decided in advance)

1. **Selection skill:** Sharpe difference vs EW-F, 90% interval above 0.
2. **Beats the market:** bias-adjusted Sharpe minus SPY's Sharpe with a 90% interval above 0,
   **and** bias-adjusted CAGR above SPY's. The bias estimate is EW minus RSP, as in the stock
   study, over this test period.
3. **Robust:** for anything passing 2: bias-adjusted Sharpe and CAGR above SPY's in both
   sub-periods, with doubled costs, and with 20 and 100 stocks.

Seven strategies are tested; a single pass at the 90% level could be chance, which is what
verdict 3 is for. Only a strategy passing 3 goes to the agent, on paper first.

## Status

- [x] Plan, data module, tests
- [x] Smoke test of the whole pipeline on 5 companies in a scratch copy (not results;
  Apple's FY2019 ratios match its accounts: gross profit / assets 0.291, ROA 0.163, asset
  growth -7.4%)
- [ ] Download (waiting for `SEC_USER_AGENT`)
- [ ] F1-F7 and benchmarks
- [ ] Robustness
- [ ] Report
