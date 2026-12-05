# Research studies

Every strategy idea in this repo is tested as a **pre-registered study**. The data, the
rules, the costs and the pass/fail criteria are written down and committed *before* any
result is seen. Each study has the same files:

| File | Purpose |
|---|---|
| `PLAN.md` | Protocol, strategies and verdict rules, fixed in advance; status checklist |
| `run.py` | Resumable runner: `--list`, `--all`, `--only ID`, `--force` |
| `results/*.json` | One file per experiment: metrics, confidence intervals, verdicts, data hashes, git commit |
| `results/daily/*.csv.gz` | Daily returns behind every number |
| `LEADERBOARD.md` | Generated summary table |
| `LOG.md` | Run-by-run journal, including mistakes found and fixed |
| `REPORT.md` | Conclusions |

All studies share the same yardstick. A strategy has to beat **buying and holding** the market
after costs, with a block-bootstrap 90% interval for the Sharpe-ratio difference that lies above
zero. It also has to keep its edge in two sub-periods and with doubled trading costs.

## Summary

| Study | Question | Data | Result |
|---|---|---|---|
| [1. Improvement study](PLAN.md) ([report](REPORT.md)) | Can a 5-day SPY direction model be improved with volatility, macro, calendar or pattern features, meta-labeling, other targets or other models? | SPY daily, 28 walk-forward years (1999-2026) | **No.** Every direction model had ROC AUC 0.48-0.50. Volatility targeting and the 200-day trend rule cut the worst drawdown from −55% to −28%…−46% at a similar Sharpe. A large-drop model (AUC 0.63) was the only real signal, but using it lost money, both as a switch and as a gradual overlay (Phase D). |
| [2. Stock selection](stocks/PLAN.md) ([report](stocks/REPORT.md)) | Does holding the "right" 50 S&P 500 stocks beat SPY? Momentum, reversal, low volatility, combinations, an XGBoost ranker | Point-in-time S&P 500 members, 2010-2026, survivorship bias measured (+1.0%/yr) and subtracted | **No.** Best: momentum, 12.2% a year after bias vs SPY's 13.7%. Low volatility had the best Sharpe (0.86 vs 0.83) but a lower return. The ML ranker had no signal (rank IC 0.003). |
| [3. Intraday](intraday/PLAN.md) ([report](intraday/REPORT.md)) | Does trading SPY within the day or only overnight beat holding it? | SPY minute bars, 2016-2026 | **No, not even at zero cost.** Daily round trips cost ~10% a year, against an edge of 2-6 basis points per trade. |
| [4. Fundamentals](fundamentals/PLAN.md) | Do company accounts and earnings releases (SEC EDGAR) pick stocks that beat SPY? | SEC XBRL filings, point in time, 2012-2026 | **Built and tested, not yet run.** The download needs an `SEC_USER_AGENT` with a contact email, as the SEC requires. |

**What the evidence says so far:** across all three completed studies, nothing derived from
prices beat buy-and-hold, whether daily timing, stock selection, machine learning or intraday
trading. Risk control (volatility targeting with a trend filter) did not raise returns, but it
reliably reduced drawdowns. That is the rule the [trading agent](../docs/AGENT.md) runs.

## Reproducing a study

Each study freezes its data once (in git-ignored folders under `data/`) and records file hashes
in every result, so reruns use identical inputs.

```bash
pip install -e ".[research,agent]"

python experiments/run.py --all              # study 1 (downloads data/study/ on first run)
python experiments/stocks/run.py --all       # study 2 (needs the data/stocks/ snapshot, below)
python experiments/intraday/run.py --all     # study 3 (needs Alpaca keys for the snapshot)
python experiments/fundamentals/run.py --download && python experiments/fundamentals/run.py --all
```

Snapshots for studies 2 and 3 are created with
`python -c "from trading_lab.research.universe import snapshot; snapshot()"` and
`python -c "from trading_lab.research.intraday import snapshot; snapshot()"`.
A run skips experiments that already have a result file, so an interrupted run resumes where
it stopped.
