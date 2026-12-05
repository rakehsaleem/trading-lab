# Intraday study: final report

Can trading SPY within the day, or only overnight, beat buying and holding it? Six strategies
were tested on 2,747 sessions (2016-01-05 to 2026-12-04) with minute bars from Alpaca's free
plan, under a protocol fixed in advance ([PLAN.md](PLAN.md)). Numbers come from
`results/*.json`.

## Bottom line

**No intraday strategy beat buy and hold, and none came close.** All six had a lower Sharpe
ratio than buy and hold with 90% intervals entirely below zero, and a lower return.
**Even with zero trading costs** none matched buy and hold's 14.3% a year.

## Results (0.02% cost per side)

| ID | Strategy | Sharpe | CAGR | Max DD | Sessions traded | Gross per trade | Δ Sharpe vs BH [90%] |
|---|---|---|---|---|---|---|---|
| BH | Buy and hold SPY | **0.84** | **14.3%** | −34% | 100% | | |
| I1 | Overnight (close to next open) | 0.01 | −0.6% | −30% | 100% | +4.0 bp | −0.84 [−1.22, −0.47] |
| I2 | Daytime (open to close) | −0.39 | −6.0% | −55% | 100% | +1.9 bp | −1.23 [−1.73, −0.79] |
| I3 | Intraday momentum (last 30 min) | −2.01 | −6.2% | −50% | 56% | −0.5 bp | −2.86 [−4.06, −1.74] |
| I4 | 30-minute opening-range breakout | −0.35 | −3.8% | −41% | 76% | +2.2 bp | −1.19 [−1.67, −0.73] |
| I5 | Gap-down fade (< −0.5%) | 0.10 | 0.5% | −23% | 13% | +6.3 bp | −0.74 [−1.36, −0.20] |
| I6 | Overnight + intraday momentum | −0.52 | −6.8% | −56% | 100% | +3.8 bp | −1.37 [−1.84, −0.98] |

With **zero costs** (an upper bound; real trading always costs something):

| | I1 | I2 | I3 | I4 | I5 | I6 | BH |
|---|---|---|---|---|---|---|---|
| Sharpe | 0.88 | 0.36 | −0.23 | 0.43 | 0.28 | 0.78 | 0.84 |
| CAGR | 9.9% | 4.0% | −0.8% | 3.8% | 1.8% | 9.1% | 14.3% |

Robustness (doubled costs, 2016-2020, 2021-2026): every strategy is behind buy and hold in every
check (`results/C.json`).

## What it shows

- **Trading every day is too expensive for the small edges available.** A round trip at 0.02%
  per side costs 0.04% a day, about 10% a year, and the strategies earn 2-6 basis points
  gross per trade. Even the most profitable one per trade, the gap-down fade (+6.3 bp),
  trades too rarely (13% of days) to come near buy and hold.
- **Overnight and daytime returns add up to buy and hold.** Holding SPY only overnight earned
  about two thirds of its return (9.9% a year before costs) with less risk; holding it only
  during the day earned the remaining third. Splitting the day does not add anything. It only
  adds trading costs and gives up part of the return.
- **Intraday momentum no longer works.** The published effect (the first half hour predicts
  the last half hour) was negative in 2016-2026 even before costs (−0.5 bp per trade).
- **The data needed care.** Alpaca's free daily bars do not always give the official close,
  and its dividend adjustment differs from Yahoo's by up to 0.95%. Both were found and fixed
  before any strategy was run (see the data note in PLAN.md). Without the fix, results on
  2016-2018 would have been off by up to 1% on the affected days.

## What this means for the agent

Intraday trading on SPY is not a route to beating the market for this project. The agent should
keep trading at most once a day at the open, where the backtests' assumptions hold. This
study also confirms that **costs, not prediction, decide intraday results.** Any future
intraday idea must earn well above 4 basis points per round trip to be worth testing.
