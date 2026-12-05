"""
Vectorised long/flat backtest without look-ahead.

Timing convention (daily bars). The signal for bar ``t`` is computed from data
known at the close of ``t``. The position *held at the close* of bar ``t`` is
therefore the previous bar's signal: ``position_t = signal_{t-1}``.

Two execution models decide *when* during bar ``t`` that position is entered:

``"close"``
    Trade at the close of ``t-1`` (the same moment the signal is known). The
    strategy earns ``position_t * r_t`` with ``r_t = close_t / close_{t-1} - 1``.
    Optimistic: it assumes you can compute the signal and trade at the exact
    closing price.

``"next_open"`` (default)
    Trade at the open of ``t``. The overnight move belongs to the old position
    and the intraday move to the new one::

        overnight_t = open_t / close_{t-1} - 1
        intraday_t  = close_t / open_t - 1
        gross_t     = (1 + position_{t-1} * overnight_t) * (1 + position_t * intraday_t) - 1

    When the position does not change this equals ``position_t * r_t``.

Each change in position costs ``cost_per_change`` (commission + slippage) as a
fraction of equity, charged on the bar the new position starts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS
from .split import chronological_split

TRADING_DAYS_PER_YEAR = 252
EXECUTION_MODES = ("close", "next_open")


def strategy_returns(
    close: pd.Series,
    signal: pd.Series,
    cost_per_change: float,
    open_: pd.Series | None = None,
    execution: str = "close",
) -> pd.DataFrame:
    """
    Net daily returns of one long/flat signal.

    Args:
        close: Close prices, oldest first.
        signal: Target position after this bar's close: 1 = fully long, 0 = flat,
            values in between = partly invested. Same index as ``close``.
        cost_per_change: Fractional cost per unit of position change (e.g. 0.0011).
        open_: Open prices; required when ``execution == "next_open"``.
        execution: ``"close"`` or ``"next_open"`` (see module docstring).

    Returns:
        DataFrame with position, position_change, cost and net ``return``.
    """
    if execution not in EXECUTION_MODES:
        raise ValueError(f"execution must be one of {EXECUTION_MODES}")
    if not close.index.equals(signal.index):
        raise ValueError("close and signal must share the same index")

    out = pd.DataFrame(index=close.index)
    position = signal.astype(float).shift(1).fillna(0.0)
    prev_position = position.shift(1).fillna(0.0)
    out["position"] = position
    out["position_change"] = (position - prev_position).abs()
    out["cost"] = out["position_change"] * cost_per_change

    if execution == "close":
        gross = position * close.pct_change().fillna(0.0)
    else:
        if open_ is None or not open_.index.equals(close.index):
            raise ValueError("next_open execution needs open prices with the same index")
        overnight = (open_ / close.shift(1) - 1).fillna(0.0)
        intraday = close / open_ - 1
        gross = (1 + prev_position * overnight) * (1 + position * intraday) - 1
    out["return"] = gross - out["cost"]
    return out


def simulate(
    close: pd.Series,
    signal: pd.Series,
    cost_per_change: float,
    open_: pd.Series | None = None,
    execution: str = "close",
) -> pd.DataFrame:
    """
    Simulate a long/flat strategy next to buy-and-hold.

    Buy-and-hold is close-to-close with no costs, as a frictionless benchmark.

    Returns:
        DataFrame with daily_return, position, position_change, cost,
        strategy_return, buy_hold_return and the two equity curves (start = 1.0).
    """
    strat = strategy_returns(close, signal, cost_per_change, open_, execution)
    out = pd.DataFrame(index=close.index)
    out["daily_return"] = close.pct_change().fillna(0.0)
    out["position"] = strat["position"]
    out["position_change"] = strat["position_change"]
    out["cost"] = strat["cost"]
    out["strategy_return"] = strat["return"]
    out["buy_hold_return"] = out["daily_return"]
    out["strategy_equity"] = (1 + out["strategy_return"]).cumprod()
    out["buy_hold_equity"] = (1 + out["buy_hold_return"]).cumprod()
    return out


def sharpe_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualised Sharpe ratio, risk-free rate 0: ``mean / std * sqrt(periods)``."""
    std = returns.std()
    # Constant returns give a tiny non-zero std from float rounding; treat as zero
    if len(returns) < 2 or np.isnan(std) or std < 1e-12:
        return 0.0
    return float(returns.mean() / std * np.sqrt(periods_per_year))


def sortino_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """
    Annualised Sortino ratio: ``mean / downside_deviation * sqrt(periods)``.

    Downside deviation = sqrt(mean(min(r, 0)^2)) over all periods, so only
    losses count as risk.
    """
    if len(returns) < 2:
        return 0.0
    downside = np.sqrt((returns.clip(upper=0.0) ** 2).mean())
    if downside < 1e-12:
        return 0.0
    return float(returns.mean() / downside * np.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough fall of an equity curve, as a negative fraction."""
    peak = equity.cummax().clip(lower=1.0)  # equity starts at 1.0 before the first bar
    return float((equity / peak - 1).min())


def performance(returns: pd.Series, position: pd.Series | None = None) -> dict[str, float]:
    """
    Standard metrics for one daily net-return series.

    ``calmar`` = CAGR / |max drawdown|; ``turnover`` = position changes per year;
    ``exposure`` = share of days in the market.
    """
    equity = (1 + returns).cumprod()
    years = len(returns) / TRADING_DAYS_PER_YEAR
    total = float(equity.iloc[-1] - 1) if len(equity) else 0.0
    cagr = float((1 + total) ** (1 / years) - 1) if years > 0 and total > -1 else -1.0
    mdd = max_drawdown(equity) if len(equity) else 0.0
    out = {
        "total_return": total,
        "cagr": cagr,
        "sharpe": sharpe_ratio(returns),
        "sortino": sortino_ratio(returns),
        "max_drawdown": mdd,
        "calmar": float(cagr / abs(mdd)) if mdd < 0 else 0.0,
    }
    if position is not None:
        out["turnover"] = float(position.diff().abs().fillna(position.iloc[0]).sum() / years)
        out["exposure"] = float(position.mean())
    return out


def summarize(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Metrics for the strategy and buy-and-hold columns of a ``simulate`` frame."""
    out = {
        "strategy": performance(frame["strategy_return"], frame["position"]),
        "buy_hold": performance(frame["buy_hold_return"]),
    }
    out["strategy"]["trades"] = float(frame["position_change"].sum())
    out["strategy"]["time_in_market"] = float(frame["position"].mean())
    return out


@dataclass
class BacktestResult:
    frame: pd.DataFrame
    metrics: dict[str, dict[str, float]]


def run_backtest(
    dataset: pd.DataFrame,
    model: Any,
    horizon_days: int,
    train_ratio: float,
    cost_per_change: float,
    execution: str = "next_open",
) -> BacktestResult:
    """
    Backtest ``model`` on the out-of-sample split of ``dataset``.

    Uses the same ``chronological_split`` as training, so only rows the model
    never saw are traded.
    """
    _, test_df = chronological_split(dataset, train_ratio=train_ratio, embargo=horizon_days)
    signal = pd.Series(model.predict(test_df[FEATURE_COLUMNS]), index=test_df.index).astype(int)
    frame = simulate(test_df["close"], signal, cost_per_change, test_df["open"], execution)
    frame.insert(0, "time", test_df["time"])
    frame.insert(1, "close", test_df["close"])
    frame.insert(2, "signal", signal)
    return BacktestResult(frame=frame, metrics=summarize(frame))
