"""
Portfolio backtest for many stocks, and the cross-sectional signals of the stock study.

Timing matches the single-asset backtest (``next_open``): weights are decided from closes
on a rebalance date s and traded at the open of the next trading day. That day's overnight
move belongs to the old holdings and its intraday move to the new ones. Between rebalances
holdings drift with prices (no daily re-weighting). Uninvested weight is cash at 0%.
Costs are charged on the traded weight: ``cost * sum(|new - old|)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252
MAX_DAILY_MOVE = 3.0  # a stock return above +300% or below -95% in a day is treated as bad data
MIN_DAILY_MOVE = -0.95


def month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each calendar month in ``index``."""
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby([index.year, index.month]).max().to_numpy())


def clean_returns(r: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    bad = (r > MAX_DAILY_MOVE) | (r < MIN_DAILY_MOVE)
    return r.mask(bad), int(bad.to_numpy().sum())


@dataclass
class PortfolioResult:
    returns: pd.Series  # daily net returns
    turnover: pd.Series  # traded weight on each trade day
    holdings: pd.Series  # number of positions after each trade


def simulate_portfolio(
    targets: pd.DataFrame,
    open_: pd.DataFrame,
    close: pd.DataFrame,
    cost: float,
    start: pd.Timestamp | None = None,
) -> PortfolioResult:
    """
    Daily returns of a portfolio that moves to ``targets`` after each signal date.

    Args:
        targets: rows = signal dates, columns = tickers, values = weights (sum <= 1).
        open_, close: price matrices on the trading calendar (same columns as targets or more).
        cost: fraction of traded value lost per unit of weight traded (one way).
        start: first date to report returns for (the portfolio is in cash before its
            first trade either way).
    """
    cols = targets.columns
    close = close.reindex(columns=cols)
    open_ = open_.reindex(columns=cols)
    dates = close.index
    c = close.to_numpy(dtype=float)
    o = open_.to_numpy(dtype=float)
    prev_c = np.vstack([np.full(len(cols), np.nan), c[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):  # zero prices become bad ticks below
        cc = c / prev_c - 1
        on = o / prev_c - 1
        intra = c / o - 1
    for arr in (cc, on, intra):
        arr[(arr > MAX_DAILY_MOVE) | (arr < MIN_DAILY_MOVE)] = np.nan
    # Missing open: the whole day's move counts as overnight.
    no_open = np.isnan(o) & ~np.isnan(cc)
    on[no_open] = cc[no_open]
    intra[no_open] = 0.0

    # Trade on the first trading day after each signal date.
    pos = dates.searchsorted(targets.index, side="right")
    trade_at = {int(p): k for k, p in enumerate(pos) if p < len(dates)}
    tw = targets.to_numpy(dtype=float)

    w = np.zeros(len(cols))
    rets = np.zeros(len(dates))
    turn: dict[pd.Timestamp, float] = {}
    nhold: dict[pd.Timestamp, int] = {}
    for t in range(1, len(dates)):
        if t in trade_at:
            r_on = np.nansum(w * on[t])
            w = _drift(w, on[t], r_on)
            new = np.nan_to_num(tw[trade_at[t]])
            traded = float(np.abs(new - w).sum())
            r_in = np.nansum(new * intra[t])
            rets[t] = (1 + r_on) * (1 + r_in) - 1 - cost * traded  # as backtest.strategy_returns
            w = _drift(new, intra[t], r_in)
            turn[dates[t]] = traded
            nhold[dates[t]] = int((new > 0).sum())
        else:
            r = np.nansum(w * cc[t])
            rets[t] = r
            w = _drift(w, cc[t], r)
    out = pd.Series(rets, index=dates)
    if start is not None:
        out = out[out.index >= start]
    return PortfolioResult(out, pd.Series(turn), pd.Series(nhold))


def _drift(w: np.ndarray, r: np.ndarray, port_r: float) -> np.ndarray:
    """Weights after one period: each grows with its own return (missing = 0%)."""
    grown = w * (1 + np.nan_to_num(r))
    return grown / (1 + port_r) if port_r > -1 else np.zeros_like(w)


# --- cross-sectional signals (all use closes up to the signal date only) ---------------------


def momentum_12_1(close: pd.DataFrame) -> pd.DataFrame:
    """Return from 12 months ago to 1 month ago (skips the last month's reversal)."""
    return close.shift(21) / close.shift(252) - 1


def reversal_1m(close: pd.DataFrame) -> pd.DataFrame:
    """Minus the last month's return: high = biggest recent loser."""
    return -(close / close.shift(21) - 1)


def low_volatility(close: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """Minus the annualized volatility of daily returns: high = calmest stock."""
    r, _ = clean_returns(close.pct_change(fill_method=None))
    return -(r.rolling(window, min_periods=int(window * 0.9)).std() * np.sqrt(TRADING_DAYS))


def eligible(close: pd.DataFrame, members: pd.DataFrame, history: int = 273) -> pd.DataFrame:
    """Index member on the date, priced on the date, and at least ``history`` days of prices."""
    priced = close.notna()
    enough = priced.rolling(history + 20, min_periods=1).sum() >= history
    return members.reindex(index=close.index, columns=close.columns, fill_value=False) & (
        priced & enough
    )


def top_n_weights(
    score: pd.DataFrame, ok: pd.DataFrame, dates: pd.DatetimeIndex, n: int
) -> pd.DataFrame:
    """Equal weights on the ``n`` highest-scoring eligible stocks at each date in ``dates``."""
    s = score.loc[dates].where(ok.loc[dates])
    ranks = s.rank(axis=1, ascending=False, method="first")
    picked = ranks <= n
    counts = picked.sum(axis=1).replace(0, np.nan)
    return picked.div(counts, axis=0).fillna(0.0)


def equal_weight(ok: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    sel = ok.loc[dates].astype(float)
    return sel.div(sel.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
