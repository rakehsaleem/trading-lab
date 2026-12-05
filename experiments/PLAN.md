# Improvement study: plan, protocol and status

Started 2026-12-05 on branch `exp/improvement-study` (built on `feat/walk-forward`).

**Goal:** test six improvement ideas one at a time against the same baseline, using one fixed
evaluation protocol, and record which (if any) help.

**If you are resuming after a crash:** read the Status checklist below and `LOG.md`, then run
`python experiments/run.py --all`. It skips every experiment that already has a result file in
`experiments/results/` and continues with the rest.

## Protocol (fixed before any result was seen)

- **Data:** frozen snapshot in `data/study/` (git-ignored; its file hashes are recorded in each
  result). SPY daily bars 1993-2026 plus external series from Yahoo Finance: `^VIX`, `^VIX3M`,
  `^TNX`, `^IRX`, `DX-Y.NYB`, `HYG`, `LQD`, `RSP`. External series are aligned to SPY dates
  using only values dated on or before each SPY bar (as-of join, forward fill).
- **Evaluation:** yearly expanding walk-forward, first test year **1999**, last 2026; embargo of
  5 bars; at least 5 years of training data; 28 test years for every experiment.
- **Execution:** signal at close *t*, fill at the open of *t+1* (`next_open`); 0.11% cost per
  unit of position change; long-only; position between 0 and 1 (no leverage, no shorting).
- **Benchmarks (same execution and costs):** buy-and-hold (BH), 200-day trend rule (TR), and the
  current model (E0).
- **Primary metric:** Sharpe ratio of daily net returns over 1999-2026.
  Secondary: Sortino, Calmar, max drawdown, CAGR, exposure, turnover; for predictive models also
  ROC AUC, accuracy vs "always up", Brier skill, years beating "always up".
- **Uncertainty:** stationary block bootstrap of daily returns (block 20 days, 2,000 resamples,
  seed 0) giving a 90% interval for the Sharpe *difference* versus BH, TR and E0.
- **Verdict per experiment** (decided in advance):
  - **Helpful:** Sharpe difference vs its comparator has a 90% interval entirely above 0.
  - **Promising:** point estimate above 0 but the interval includes 0, *and* a supporting sign
    (lower max drawdown, or AUC > 0.52 for predictive models).
  - **Not helpful:** otherwise.
- **Multiple testing:** about 16 configurations are tried. With that many tries, one "helpful"
  result at the 90% level could appear by chance, so a single win is re-checked in the robustness
  phase (doubled costs, two sub-periods) before it counts.
- **No tuning on test years:** every parameter below is fixed now. E6c tunes hyper-parameters,
  but only with inner time-series cross-validation inside each training window.

## Experiments

| ID | Idea | What changes vs E0 | Comparator |
|---|---|---|---|
| E0 | Baseline | 11 price features, XGBoost depth 3, target "up in 5 days", long if P ≥ 0.5 | BH, TR |
| E1a | Volatility regime: features | + VIX level, VIX/VIX3M, 5-day VIX change, vol-of-vol, 5d/60d realized-vol ratio | E0 |
| E1b | Volatility targeting (no model) | BH and TR sized by 15% annual vol target / 20-day EWMA vol forecast, capped at 1 | BH, TR |
| E1c | Regime diagnostic | E0 and BH results split by VIX regime (causal expanding terciles); report only | — |
| E2a | Cross-asset / macro features | + curve slope (10y − 13w), its 20-day change, HYG/LQD 20-day momentum, dollar 20-day return, RSP/SPY 20-day momentum | E0 |
| E2b | Calendar features | + turn-of-month flag, day of week, month | E0 |
| E3a | Meta-labeling: filter | Model trained only on days the trend rule is long; label "up in 5 days"; long if TR long and P ≥ 0.5 | TR |
| E3b | Meta-labeling: sizing | Position = TR signal × P | TR |
| E4a | Target: large drop | Label "5-day return < −2%"; flat when P > 2 × training base rate, else long | BH |
| E4b | Target: triple barrier | Label by first touch of ±1σ√5 barriers within 5 days (σ = 20-day vol); long if P ≥ 0.5 | E0 |
| E4c | Target: vol-adjusted return | XGBoost regressor on 5-day return / σ; long if prediction > 0; report rank IC | E0 |
| E5 | Matrix profile / motifs | + left-matrix-profile discord distance (m = 20, 60) and the 5-day return that followed the nearest past motif (m = 20, 60); all causal | E0 |
| E6a | Model: logistic regression | L2 logistic regression, standardized, median-imputed (fit on train only) | E0 |
| E6b | Model: random forest | 300 trees, depth 4, min leaf 50 | E0 |
| E6c | Model: tuned XGBoost | depth {2,3,4} × trees {100,300} × learning rate {0.03,0.1}, chosen by 3-split inner time-series CV in each training window | E0 |
| E6d | Diagnostic | Feature importance stability of E0 across folds (rank correlation); report only | — |

Phase B combines everything rated helpful or promising. Phase C re-tests the best result with
doubled costs and in two sub-periods (1999-2012, 2013-2026).

## Status

- [x] Framework: research modules, runner, tests, data snapshot
- [x] E0 baseline + BH + TR
- [x] E1a / E1b / E1c volatility regime
- [x] E2a / E2b cross-asset, macro, calendar
- [x] E3a / E3b meta-labeling
- [x] E4a / E4b / E4c alternative targets
- [x] E5 matrix profile
- [x] E6a / E6b / E6c / E6d models
- [ ] Phase B: combination
- [ ] Phase C: robustness
- [ ] Final report (`experiments/REPORT.md`)
