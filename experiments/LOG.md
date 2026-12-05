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
- 2026-12-05T04:06 **E2a** done: E2a vs E0: Sharpe 0.34 (+0.01 [-0.14, +0.15]) -> promising; AUC 0.487
- 2026-12-05T04:06 **E2b** done: E2b vs E0: Sharpe 0.39 (+0.06 [-0.01, +0.13]) -> promising; AUC 0.495
- 2026-12-05T04:06 **E3a** done: E3a vs TR: Sharpe 0.38 (-0.12 [-0.20, -0.04]) -> not helpful; AUC 0.478
- 2026-12-05T04:06 **E3b** done: E3b vs TR: Sharpe 0.37 (-0.13 [-0.18, -0.08]) -> not helpful; AUC 0.478
- Note (ideas 2-3): calendar features (E2b) are the strongest model change so far (+0.06 Sharpe, interval just touches 0). Macro features (E2a) add nothing (+0.01). Meta-labeling the trend rule (E3a/E3b) reliably hurts it (-0.12/-0.13, intervals below 0): the model cannot tell good trend days from bad ones (AUC 0.478 on trend-on days) and filtering just removes good days.
- 2026-12-05T04:07 **E4a** done: E4a vs BH: Sharpe 0.39 (-0.13 [-0.25, -0.02]) -> not helpful; AUC 0.626
- 2026-12-05T04:07 **E4b** done: E4b vs E0: Sharpe 0.38 (+0.04 [-0.04, +0.13]) -> promising; AUC 0.490
- 2026-12-05T04:07 **E4c** done: E4c vs E0: Sharpe 0.26 (-0.07 [-0.20, +0.06]) -> not helpful
- 2026-12-05T04:07 **E5** done: E5 vs E0: Sharpe 0.34 (+0.01 [-0.10, +0.12]) -> promising; AUC 0.499
- 2026-12-05T04:07 **E6a** done: E6a vs E0: Sharpe 0.51 (+0.18 [+0.05, +0.30]) -> helpful; AUC 0.500
- 2026-12-05T04:07 **E6b** done: E6b vs E0: Sharpe 0.51 (+0.17 [+0.09, +0.27]) -> helpful; AUC 0.498
- 2026-12-05T04:10 **E6c** done: E6c vs E0: Sharpe 0.56 (+0.22 [+0.13, +0.32]) -> helpful; AUC 0.491
- 2026-12-05T04:10 **E6d** done: diagnostic saved
- Note (ideas 4-6): E6a/E6b/E6c are "helpful" vs E0 by the pre-registered rule, but their AUC is about 0.50 and they are long 94-97% of the time: they beat E0 by drifting towards buy-and-hold (Sharpe 0.51-0.56 vs BH 0.52), not by predicting. They must be judged against BH in Phase C. E4a is the only model with real skill (AUC 0.626, Brier skill +2.2% for "drop > 2% in 5 days"), but using it as an on/off switch costs Sharpe (-0.13 vs BH) because it also sits out rebounds. E4c (regression) and E5 (matrix profile) add nothing; E6d: feature-importance rankings are stable year to year (0.84) but drift over decades (0.18 first vs last).
- 2026-12-05T04:15 **B1** done: B1 vs BH: Sharpe 0.44 (-0.08 [-0.17, +0.02]) -> not helpful; B1 vs E0: Sharpe 0.44 (+0.11 [-0.02, +0.23]) -> promising; AUC 0.489
- 2026-12-05T04:19 **B2** done: B2 vs BH: Sharpe 0.50 (-0.02 [-0.13, +0.10]) -> not helpful; B2 vs E0: Sharpe 0.50 (+0.17 [+0.03, +0.31]) -> helpful; AUC 0.494
- 2026-12-05T04:19 **B3** done: B3 vs BH: Sharpe 0.44 (-0.08 [-0.23, +0.07]) -> not helpful; B3 vs BH_vt: Sharpe 0.44 (-0.12 [-0.22, -0.03]) -> not helpful
- 2026-12-05T04:19 **C** FAILED: AttributeError: 'numpy.ndarray' object has no attribute 'to_numpy'
- 2026-12-05T04:19 **C** done: diagnostic saved
- Note (Phases B-C): combining all promising pieces made things worse than E6c alone (B1 Sharpe 0.44, B2 0.50 vs E6c 0.56). Against buy-and-hold nothing passes Phase C; the closest are vol-targeted BH (+0.05, negative in 1999-2012) and E6c (+0.04, interval includes 0). Study complete; conclusions in REPORT.md.
- 2026-12-05T09:11 **D** done: D1 vs BH: Sharpe 0.45 (-0.07 [-0.14, +0.02]) -> not helpful; D2 vs BH_vt: Sharpe 0.51 (-0.06 [-0.12, +0.01]) -> not helpful; D2 vs BH: Sharpe 0.51 (-0.01 [-0.17, +0.14]) -> not helpful; D3 vs TR_vt: Sharpe 0.48 (-0.06 [-0.11, -0.01]) -> not helpful; D3 vs BH: Sharpe 0.48 (-0.03 [-0.29, +0.21]) -> not helpful; AUC 0.626
