# Study log

One line per finished experiment (written by `experiments/run.py`), plus notes.

- 2026-12-05T04:05 **BENCH** done: TR vs BH: Sharpe 0.51 (-0.01 [-0.27, +0.23]) -> not helpful
- 2026-12-05T04:05 **E0** done: E0 vs BH: Sharpe 0.33 (-0.18 [-0.28, -0.09]) -> not helpful; E0 vs TR: Sharpe 0.33 (-0.17 [-0.42, +0.10]) -> not helpful; AUC 0.493
- 2026-12-05T04:05 **E1a** done: E1a vs E0: Sharpe 0.33 (+0.00 [-0.10, +0.12]) -> promising; AUC 0.486
- 2026-12-05T04:05 **E1b** done: BH_voltarget vs BH: Sharpe 0.57 (+0.05 [-0.08, +0.16]) -> promising; TR_voltarget vs TR: Sharpe 0.54 (+0.04 [-0.02, +0.10]) -> promising
- 2026-12-05T04:05 **E1c** done: diagnostic saved
- 2026-12-05T04:06 **E1c** done: diagnostic saved
- Note (E1c): the first E1c run grouped day-t returns by VIX at the close of t, which peeks (VIX falls on up days) and gave an impossible Sharpe of 4.2 for "low VIX". Fixed to use the regime known at t-1 and re-run; only the fixed result is kept.
- Note (idea 1): E0's AUC is about 0.50 in low, mid and high VIX regimes, so no regime hides a signal. Volatility targeting (E1b) raises Sharpe by +0.05 (BH) and +0.04 (TR) without any model; neither interval clears 0, so "promising", not "helpful". E1a is "promising" only on a technicality: Sharpe +0.00 with a smaller drawdown, AUC 0.486.
