# Improvement study: final report

Six improvement ideas for the SPY direction model, tested one at a time on 28 years of
walk-forward out-of-sample data (1999-2026), with a protocol and verdict rule fixed in
[PLAN.md](PLAN.md) before any result was seen. Every number below comes from
`experiments/results/*.json`; the full table is in [LEADERBOARD.md](LEADERBOARD.md) and the
run-by-run journal in [LOG.md](LOG.md).

## Bottom line

**None of the six ideas produced a strategy that robustly beats buy-and-hold on a
risk-adjusted basis.** The pre-registered bar was a Sharpe improvement over buy-and-hold whose
90% interval is above zero, holding in both sub-periods and with doubled costs. Nothing passed.

What the study did establish:

1. **Daily price, volatility, macro, calendar and pattern features carry no usable signal for
   SPY's 5-day direction.** ROC AUC stayed between 0.48 and 0.50 for every direction model,
   including the 29-feature combination with tuned hyper-parameters.
2. **Model changes "helped" only by staying invested.** Logistic regression, random forest and
   tuned XGBoost beat the baseline model by 0.17-0.22 Sharpe, but they are long 94-97% of the
   time and end up at buy-and-hold's Sharpe (0.51-0.56 vs 0.52).
3. **Large drops are partly predictable** (E4a, AUC 0.626, Brier skill +2.2%). This is the only
   genuine predictive skill found, but switching out of the market on it costs more in missed
   rebounds than it saves.
4. **Risk control works without any prediction.** Volatility targeting and the 200-day trend
   rule do not raise Sharpe reliably, but they cut the worst drawdown from -55% to between -28%
   and -46% at a similar Sharpe.

## Results by idea

Sharpe difference is versus the comparator, with a 90% block-bootstrap interval. Buy-and-hold
(BH): Sharpe 0.52, CAGR about 8.5%, max drawdown -55%.

| # | Idea | Experiment | Sharpe | Δ Sharpe [90% CI] | vs | Max DD | AUC | Verdict |
|---|---|---|---|---|---|---|---|---|
| 0 | Baseline | E0: 11 price features, XGBoost | 0.33 | −0.18 [−0.28, −0.09] | BH | −63% | 0.493 | not helpful |
| 1 | Volatility regime | E1a: + VIX features | 0.33 | +0.00 [−0.10, +0.12] | E0 | −62% | 0.486 | promising (technically) |
| 1 | | E1b: BH with vol targeting | 0.57 | +0.05 [−0.08, +0.16] | BH | −46% | | promising |
| 1 | | E1b: trend rule with vol targeting | 0.54 | +0.04 [−0.02, +0.10] | TR | −28% | | promising |
| 2 | Cross-asset / macro | E2a: + yield curve, credit, dollar, breadth | 0.34 | +0.01 [−0.14, +0.15] | E0 | −50% | 0.487 | promising (technically) |
| 2 | Calendar | E2b: + turn of month, weekday, month | 0.39 | +0.06 [−0.01, +0.13] | E0 | −62% | 0.495 | promising |
| 3 | Meta-labeling | E3a: filter trend signals | 0.38 | −0.12 [−0.20, −0.04] | TR | −32% | 0.478 | not helpful (hurts) |
| 3 | | E3b: size trend signals | 0.37 | −0.13 [−0.18, −0.08] | TR | −24% | 0.478 | not helpful (hurts) |
| 4 | Better target | E4a: large drop, step aside | 0.39 | −0.13 [−0.25, −0.02] | BH | −58% | **0.626** | not helpful |
| 4 | | E4b: triple barrier | 0.38 | +0.04 [−0.04, +0.13] | E0 | −59% | 0.490 | promising |
| 4 | | E4c: vol-adjusted return (regression) | 0.26 | −0.07 [−0.20, +0.06] | E0 | −62% | | not helpful |
| 5 | Matrix profile | E5: + discord and motif features | 0.34 | +0.01 [−0.10, +0.12] | E0 | −62% | 0.499 | promising (technically) |
| 6 | Models | E6a: logistic regression | 0.51 | +0.18 [+0.05, +0.30] | E0 | −48% | 0.500 | helpful vs E0 only |
| 6 | | E6b: random forest | 0.51 | +0.17 [+0.09, +0.27] | E0 | −54% | 0.498 | helpful vs E0 only |
| 6 | | E6c: tuned XGBoost | 0.56 | +0.22 [+0.13, +0.32] | E0 | −52% | 0.491 | helpful vs E0 only |

"Promising (technically)" means the rule was met only through a point estimate of +0.00 to
+0.01 together with a smaller drawdown. It should not be read as evidence.

### Combination (Phase B)

| Experiment | Sharpe | Δ vs BH [90% CI] | Max DD | AUC |
|---|---|---|---|---|
| B1: all 29 promising features + tuned XGBoost | 0.44 | −0.08 [−0.17, +0.02] | −51% | 0.489 |
| B2: B1 with triple-barrier target | 0.50 | −0.02 [−0.13, +0.10] | −50% | 0.494 |
| B3: B1 sized by volatility targeting | 0.44 | −0.08 [−0.23, +0.07] | −43% | |

Adding every promising piece together made results *worse* than tuned XGBoost on the original
11 features (E6c, Sharpe 0.56). Extra features gave the model more noise to fit.

### Robustness vs buy-and-hold (Phase C)

| Strategy | Full period | 1999-2012 | 2013-2026 | Doubled costs | Passes |
|---|---|---|---|---|---|
| E6c tuned XGBoost | +0.04 [−0.02, +0.10] | +0.05 | +0.01 | +0.00 | no |
| BH with vol targeting | +0.05 [−0.08, +0.16] | −0.03 | +0.08 | +0.02 | no |
| Trend rule with vol targeting | +0.02 [−0.23, +0.26] | −0.04 | −0.02 | −0.05 | no |
| Trend rule | −0.01 [−0.27, +0.23] | −0.07 | −0.04 | −0.08 | no |
| E6a logistic regression | −0.01 [−0.10, +0.09] | −0.04 | +0.01 | −0.09 | no |
| E6b random forest | −0.01 [−0.07, +0.06] | +0.01 | −0.05 | −0.06 | no |
| B1 / B2 / B3 | −0.08 / −0.02 / −0.08 | | | | no |

### Phase D: large-drop model as a gradual risk overlay

Added after the main study (pre-registered in PLAN.md). Exposure was scaled by
`min(1, base rate / P(large drop))`. It was reduced on 39% of days and halved on 6%.

| Strategy | Sharpe | CAGR | Max DD | Δ Sharpe vs comparator [90% CI] | Passes |
|---|---|---|---|---|---|
| D1: BH × overlay | 0.45 | 6.0% | −48% | −0.07 [−0.14, +0.02] vs BH | no |
| D2: vol-targeted BH × overlay | 0.51 | 5.3% | −45% | −0.06 [−0.12, +0.01] vs BH with vol targeting | no |
| D3: trend + vol target × overlay (the agent's rule) | 0.48 | 4.4% | −30% | **−0.06 [−0.11, −0.01]** vs TR with vol targeting | no |

**The overlay hurts.** Large drops are partly predictable because they happen in volatile
markets, and volatility targeting already cuts exposure there. Cutting further mostly misses
the sharp rebounds that follow. D3 is significantly worse than the agent's current rule, so
the agent stays as it is.

## What I would do next

The direction of SPY over 5 days was not predictable from any of these inputs, and the method
itself is able to find an edge when one exists (`test_walk_forward_detects_a_real_edge`). So:

1. **Stop predicting direction; manage risk instead.** The results support a simple,
   explainable rule-based portfolio: buy-and-hold or the trend rule, sized by volatility
   targeting. It is not proven to raise Sharpe, but it reliably lowers drawdown
   (−28% to −46% vs −55%). The trading agent ([docs/AGENT.md](../docs/AGENT.md)) runs the
   trend rule with volatility targeting for this reason.
2. ~~Use the one real signal as a risk input, not a switch.~~ Tested in Phase D (above): the
   gradual overlay also hurts, so it is not used.
3. **If direction prediction is still the goal, change the data, not the model:** intraday
   data, options-implied information (skew, put/call ratios), positioning and flows, or
   earnings and news sentiment. Daily OHLCV-derived features have now been tested thoroughly.
4. **Keep the baseline honest.** Any future model must beat buy-and-hold (not E0) with the
   Phase C checks.

The follow-up studies (stock selection, intraday trading and company fundamentals) are listed
in [experiments/README.md](README.md).

## Caveats

- About 20 configurations were tested; at a 90% level one or two "helpful" results could
  appear by chance. That is why Phase C exists.
- Results are for one asset (SPY), daily bars and a 5-day horizon.
- External series start later than SPY (VIX3M 2006, HYG 2007, RSP 2003, LQD 2002); before
  that those features are missing and XGBoost handles them as missing values.
- Yahoo Finance data was frozen once (`data/study/`, hashes in every result file), so all
  experiments saw identical data.
