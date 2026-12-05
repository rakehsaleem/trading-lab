"""End-to-end CLI run on synthetic data in a temporary project root (no network)."""

import json

from conftest import make_ohlcv

from trading_lab.cli import main


def test_offline_pipeline(project_root, capsys) -> None:
    make_ohlcv(1200).to_csv(project_root / "data/raw/SPY_D1_20260101_000000.csv", index=False)

    assert main(["features"]) == 0
    assert (project_root / "data/processed/spy_featured.csv").exists()

    assert main(["train"]) == 0
    meta = json.loads((project_root / "models/xgboost_spy_v1.meta.json").read_text())
    assert meta["embargo"] == meta["horizon_days"] == 5
    assert meta["train_period"][1] < meta["test_period"][0]

    out_csv = project_root / "bt.csv"
    assert main(["backtest", "--save-csv", str(out_csv)]) == 0
    assert out_csv.exists()

    assert main(["predict", "--offline"]) == 0
    out = capsys.readouterr().out
    assert "P(close 5 trading days later is higher)" in out


def test_missing_data_gives_clean_error(project_root, capsys) -> None:
    assert main(["features"]) == 1
    assert "trading-lab fetch" in capsys.readouterr().err


def test_model_with_other_features_is_rejected(project_root, capsys) -> None:
    make_ohlcv(1200).to_csv(project_root / "data/raw/SPY_D1_20260101_000000.csv", index=False)
    assert main(["run"]) == 0
    meta_path = project_root / "models/xgboost_spy_v1.meta.json"
    meta = json.loads(meta_path.read_text())
    meta["features"] = ["close", "ema_20"]
    meta_path.write_text(json.dumps(meta))
    assert main(["predict", "--offline"]) == 1
    assert "different features" in capsys.readouterr().err


def test_walkforward_command(project_root, capsys) -> None:
    make_ohlcv(2600).to_csv(project_root / "data/raw/SPY_D1_20260101_000000.csv", index=False)
    (project_root / "config/config.yaml").write_text(
        "evaluation:\n  min_train_years: 2\nmodel:\n  n_estimators: 20\n"
    )
    assert main(["features"]) == 0
    assert main(["walkforward"]) == 0
    out = capsys.readouterr().out
    assert "trend_sma200" in out and "Brier score" in out
    summary = json.loads((project_root / "reports/walkforward_summary.json").read_text())
    assert summary["folds"] >= 5 and summary["execution"] == "next_open"
    assert (project_root / "reports/walkforward_daily.csv").exists()
