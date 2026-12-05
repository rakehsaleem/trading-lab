"""
Command-line interface: ``trading-lab <command>``.

    trading-lab fetch       download daily bars to data/raw
    trading-lab features    build data/processed/<symbol>_featured.csv
    trading-lab train       train and save the model to models/
    trading-lab backtest    backtest the model on the out-of-sample period
    trading-lab predict     predict from the latest completed bar
    trading-lab walkforward retrain yearly, test each following year, compare with baselines
    trading-lab run         features -> train -> backtest (add --fetch to download first)
    trading-lab agent ...   paper/live trading agent: run, status, kill, resume

Every command reads ``config/config.yaml`` (or the example) unless ``--config`` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import data as data_mod
from .agent.commands import add_agent_parser
from .backtest import TRADING_DAYS_PER_YEAR, run_backtest
from .config import Settings, load_config
from .evaluation import walk_forward
from .features import FEATURE_COLUMNS, build_dataset
from .ingestion import drop_incomplete_bar, fetch_daily_bars
from .model import load_model, save_model, train
from .paths import get_project_root
from .predict import predict_latest


def _pct(x: float) -> str:
    return f"{x * 100:6.2f}%"


def cmd_fetch(s: Settings, args: argparse.Namespace) -> int:
    bars = args.bars if args.bars is not None else s.lookback
    df = fetch_daily_bars(s.symbol, num_bars=bars)
    path = data_mod.save_raw(df, s.symbol)
    print(
        f"Fetched {len(df)} {s.symbol} bars, {df['time'].iloc[0].date()} to "
        f"{df['time'].iloc[-1].date()}"
    )
    print(f"Saved {path}")
    return 0


def cmd_features(s: Settings, args: argparse.Namespace) -> int:
    raw = data_mod.load_raw_data(s.symbol, filename=args.raw_file)
    ds = build_dataset(raw, horizon_days=s.horizon)
    path = data_mod.save_processed(ds, s.symbol)
    print(
        f"Built {len(FEATURE_COLUMNS)} features, horizon {s.horizon}: "
        f"{len(raw)} raw bars -> {len(ds)} usable rows"
    )
    print(f"Saved {path}")
    return 0


def cmd_train(s: Settings, args: argparse.Namespace) -> int:
    ds = data_mod.load_processed_data(s.symbol)
    result = train(
        ds,
        s.horizon,
        s.train_ratio,
        s.n_estimators,
        s.learning_rate,
        s.random_state,
        s.max_depth,
    )
    path = save_model(result, s.model_name)
    meta = result.metadata
    print(
        f"Trained {meta['model_type']} on {meta['train_period'][0][:10]} .. "
        f"{meta['train_period'][1][:10]}; test {meta['test_period'][0][:10]} .. "
        f"{meta['test_period'][1][:10]} (embargo {meta['embargo']} rows)"
    )
    print(f"{'':8s}{'accuracy':>10s}{'always-up':>11s}{'ROC AUC':>9s}{'rows':>7s}")
    for split in ("train", "test"):
        m = meta["metrics"][split]
        print(
            f"{split:8s}{m['accuracy']:10.3f}{m['always_up_accuracy']:11.3f}"
            f"{m['roc_auc']:9.3f}{m['rows']:7d}"
        )
    test = meta["metrics"]["test"]
    if test["accuracy"] <= test["always_up_accuracy"]:
        print("WARNING: test accuracy does not beat always predicting 'up'")
    print(f"Saved {path}")
    return 0


def cmd_backtest(s: Settings, args: argparse.Namespace) -> int:
    ds = data_mod.load_processed_data(s.symbol)
    model, _ = load_model(s.model_name)
    result = run_backtest(ds, model, s.horizon, s.train_ratio, s.cost, s.execution)
    f = result.frame
    print(
        f"Backtest {f['time'].iloc[0].date()} .. {f['time'].iloc[-1].date()} "
        f"({len(f)} bars), cost per position change {s.cost * 100:.2f}%, "
        f"execution {s.execution}"
    )
    print(f"{'':10s}{'total':>9s}{'CAGR':>9s}{'Sharpe':>8s}{'max DD':>9s}")
    for label in ("strategy", "buy_hold"):
        m = result.metrics[label]
        print(
            f"{label:10s}{_pct(m['total_return']):>9s}{_pct(m['cagr']):>9s}"
            f"{m['sharpe']:8.2f}{_pct(m['max_drawdown']):>9s}"
        )
    st = result.metrics["strategy"]
    print(f"trades {st['trades']:.0f}, time in market {st['time_in_market'] * 100:.1f}%")
    if args.save_csv:
        Path(args.save_csv).parent.mkdir(parents=True, exist_ok=True)
        f.to_csv(args.save_csv, index=False)
        print(f"Saved {args.save_csv}")
    return 0


def cmd_predict(s: Settings, args: argparse.Namespace) -> int:
    model, meta = load_model(s.model_name)
    if args.offline:
        bars = data_mod.load_raw_data(s.symbol, filename=args.raw_file)
        source = "latest file in data/raw"
    else:
        bars = drop_incomplete_bar(fetch_daily_bars(s.symbol))
        source = "Yahoo Finance"
    p = predict_latest(bars, model)
    h = meta["horizon_days"]
    print(f"{s.symbol} close on {p['time'].date()}: {p['close']:.2f} (data: {source})")
    print(
        f"P(close {h} trading days later is higher) = {p['prob_up'] * 100:.1f}% -> {p['direction']}"
    )
    test = meta["metrics"]["test"]
    print(
        f"Model test accuracy {test['accuracy']:.3f} vs always-up "
        f"{test['always_up_accuracy']:.3f}, ROC AUC {test['roc_auc']:.3f}. "
        "Probabilities are uncalibrated."
    )
    return 0


def cmd_walkforward(s: Settings, args: argparse.Namespace) -> int:
    ds = data_mod.load_processed_data(s.symbol)
    first = args.first_test_year if args.first_test_year is not None else s.first_test_year
    wf = walk_forward(
        ds,
        horizon_days=s.horizon,
        model_params=s.model_params,
        cost_per_change=s.cost,
        execution=s.execution,
        min_train_rows=int(s.min_train_years * TRADING_DAYS_PER_YEAR),
        first_test_year=first,
        trend_window=s.trend_window,
    )
    sm = wf.summary
    print(
        f"Walk-forward: {sm['folds']} yearly folds, test {sm['test_period'][0][:10]} .. "
        f"{sm['test_period'][1][:10]}, execution {sm['execution']}, "
        f"cost {sm['cost_per_change'] * 100:.2f}% per change, max_depth {s.max_depth}"
    )
    print()
    print("Per test year (accuracy vs always-up, and net return of each strategy):")
    cols = [c for c in wf.folds.columns if c.startswith("return_")]
    header = f"{'year':>6s}{'acc':>7s}{'up':>7s}{'AUC':>7s}" + "".join(
        f"{c.removeprefix('return_'):>13s}" for c in cols
    )
    print(header)
    for year, row in wf.folds.iterrows():
        print(
            f"{year:>6d}{row['accuracy']:7.3f}{row['always_up_accuracy']:7.3f}"
            f"{row['roc_auc']:7.3f}" + "".join(f"{_pct(row[c]):>13s}" for c in cols)
        )
    print()
    print("Strategies over all test years (net of costs):")
    print(
        f"{'':16s}{'CAGR':>8s}{'Sharpe':>8s}{'Sortino':>8s}{'max DD':>9s}"
        f"{'Calmar':>8s}{'trades/yr':>10s}{'exposure':>9s}"
    )
    for name, m in wf.strategies.iterrows():
        print(
            f"{name:16s}{_pct(m['cagr']):>8s}{m['sharpe']:8.2f}{m['sortino']:8.2f}"
            f"{_pct(m['max_drawdown']):>9s}{m['calmar']:8.2f}{m['turnover']:10.1f}"
            f"{m['exposure'] * 100:8.0f}%"
        )
    print()
    print("Probability calibration (equal-count buckets of predicted P(up)):")
    print(f"{'rows':>6s}{'predicted':>11s}{'observed':>10s}")
    for _, row in wf.calibration.iterrows():
        print(f"{row['rows']:6.0f}{row['mean_predicted']:11.3f}{row['observed_up_rate']:10.3f}")
    print()
    print(
        f"Accuracy {sm['accuracy']:.3f} vs always-up {sm['always_up_accuracy']:.3f}; "
        f"beat always-up in {sm['folds_beating_always_up']}/{sm['folds']} years; "
        f"mean edge {sm['mean_accuracy_edge'] * 100:+.1f} pts "
        f"(std error {sm['accuracy_edge_std_error'] * 100:.1f}); ROC AUC {sm['roc_auc']:.3f}"
    )
    print(
        f"Brier score {sm['brier']:.4f} vs {sm['brier_base_rate']:.4f} for the training base "
        f"rate (skill {sm['brier_skill'] * 100:+.1f}%; above 0 means better probabilities)"
    )

    out_dir = Path(args.save_dir) if args.save_dir else get_project_root() / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    wf.folds.to_csv(out_dir / "walkforward_folds.csv")
    wf.daily.to_csv(out_dir / "walkforward_daily.csv", index=False)
    wf.strategies.to_csv(out_dir / "walkforward_strategies.csv")
    wf.calibration.to_csv(out_dir / "walkforward_calibration.csv", index=False)
    (out_dir / "walkforward_summary.json").write_text(json.dumps(sm, indent=2), encoding="utf-8")
    print(f"Saved reports to {out_dir}")
    return 0


def cmd_run(s: Settings, args: argparse.Namespace) -> int:
    steps = ([cmd_fetch] if args.fetch else []) + [cmd_features, cmd_train, cmd_backtest]
    for step in steps:
        print(f"== {step.__name__.removeprefix('cmd_')}")
        step(s, args)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="trading-lab", description="Trading Lab research pipeline."
    )
    parser.add_argument(
        "--config", help="YAML config file (default: config/config.yaml, else the example)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("fetch", help="download daily bars to data/raw")
    p.add_argument("--bars", type=int, help="keep the most recent N bars (default: lookback_days)")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("features", help="build the processed dataset")
    p.add_argument("--raw-file", help="file in data/raw (default: newest for the symbol)")
    p.set_defaults(func=cmd_features)

    p = sub.add_parser("train", help="train and save the model")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("backtest", help="backtest on the out-of-sample period")
    p.add_argument("--save-csv", help="write the daily backtest frame to this CSV")
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("predict", help="predict from the latest completed bar")
    p.add_argument("--offline", action="store_true", help="use data/raw instead of downloading")
    p.add_argument("--raw-file", help="with --offline: file in data/raw")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("walkforward", help="yearly walk-forward evaluation vs baselines")
    p.add_argument("--first-test-year", type=int, help="earliest test year (default: config)")
    p.add_argument("--save-dir", help="directory for CSV/JSON reports (default: reports/)")
    p.set_defaults(func=cmd_walkforward)

    p = sub.add_parser("run", help="features -> train -> backtest")
    p.add_argument("--fetch", action="store_true", help="download fresh data first")
    p.add_argument("--bars", type=int, help="with --fetch: keep the most recent N bars")
    p.add_argument("--raw-file", help="file in data/raw (default: newest)")
    p.add_argument("--save-csv", help="write the backtest frame to this CSV")
    p.set_defaults(func=cmd_run)

    add_agent_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "agent":
            return args.func(args)
        settings = Settings(load_config(args.config))
        return args.func(settings, args)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
