"""
Candidate feature groups for the study. All are causal: the value at bar ``t``
uses only data dated on or before ``t``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .study_data import trading_date

TRADING_DAYS = 252


def realized_vol(close: pd.Series, window: int) -> pd.Series:
    """Rolling std of daily log returns (daily units)."""
    return np.log(close).diff().rolling(window, min_periods=window).std()


def volatility_features(close: pd.Series, ext: pd.DataFrame) -> pd.DataFrame:
    """
    Volatility-regime features (E1a).

    - ``vix``:            VIX close (implied 30-day vol, %)
    - ``vix_term``:       VIX / VIX3M - 1; > 0 means near-term fear above longer-term (stress)
    - ``vix_chg_5``:      ln(VIX_t / VIX_{t-5})
    - ``vol_of_vol``:     20-day std of daily changes in ln(VIX)
    - ``rv_ratio_5_60``:  realized vol over 5 days / over 60 days (vol is rising if > 1)
    - ``vix_rv_spread``:  VIX/100/sqrt(252) - 20-day realized vol (implied minus realized)
    """
    vix = ext["^VIX"]
    lv = np.log(vix)
    rv20 = realized_vol(close, 20)
    return pd.DataFrame(
        {
            "vix": vix,
            "vix_term": vix / ext["^VIX3M"] - 1,
            "vix_chg_5": lv.diff(5),
            "vol_of_vol": lv.diff().rolling(20, min_periods=20).std(),
            "rv_ratio_5_60": realized_vol(close, 5) / realized_vol(close, 60),
            "vix_rv_spread": vix / 100 / np.sqrt(TRADING_DAYS) - rv20,
        },
        index=close.index,
    )


def macro_features(close: pd.Series, ext: pd.DataFrame) -> pd.DataFrame:
    """
    Cross-asset and macro features (E2a).

    - ``curve_slope``:     10-year yield - 13-week yield (percentage points)
    - ``curve_chg_20``:    20-day change of the slope
    - ``credit_mom_20``:   20-day log change of HYG/LQD (falls when credit stress rises)
    - ``dollar_ret_20``:   20-day log return of the dollar index
    - ``breadth_mom_20``:  20-day log change of RSP/SPY (equal-weight vs cap-weight)
    """
    slope = ext["^TNX"] - ext["^IRX"]
    return pd.DataFrame(
        {
            "curve_slope": slope,
            "curve_chg_20": slope.diff(20),
            "credit_mom_20": np.log(ext["HYG"] / ext["LQD"]).diff(20),
            "dollar_ret_20": np.log(ext["DX-Y.NYB"]).diff(20),
            "breadth_mom_20": np.log(ext["RSP"] / close).diff(20),
        },
        index=close.index,
    )


def calendar_features(times: pd.Series) -> pd.DataFrame:
    """
    Calendar features (E2b).

    - ``turn_of_month``: 1 on the last trading day of a month and the first three of the next.
      Whether a day is the last of its month is known in advance from the exchange calendar,
      approximated here by the next bar starting a new month.
    - ``day_of_week``: 0 = Monday ... 4 = Friday
    - ``month``: 1-12
    """
    d = trading_date(times)
    month_id = (d.dt.year * 12 + d.dt.month).to_numpy()
    nxt = np.append(month_id[1:], -1)  # -1: no next bar known
    last_day = (nxt != month_id) & (nxt != -1)
    first_three = pd.Series(month_id).groupby(month_id).cumcount().to_numpy() < 3
    return pd.DataFrame(
        {
            "turn_of_month": (last_day | first_three).astype(int),
            "day_of_week": d.dt.day_of_week.to_numpy(),
            "month": d.dt.month.to_numpy(),
        },
        index=times.index,
    )


def matrix_profile_features(
    close: pd.Series, windows: tuple[int, ...] = (20, 60), horizon: int = 5
) -> pd.DataFrame:
    """
    Matrix-profile features (E5), computed causally.

    For each window length ``m`` the subsequence is the last ``m`` log prices ending at ``t``
    (z-normalized). Using only subsequences that END before it (the *left* matrix profile):

    - ``mp_discord_{m}``: distance to the most similar earlier subsequence. Large = the recent
      pattern is unusual (a "discord").
    - ``mp_motif_ret_{m}``: the ``horizon``-day log return that followed that most similar
      earlier subsequence. NaN when that return was not yet known at ``t``.

    stumpy's left nearest-neighbour index only searches subsequences that start earlier, so
    the values at ``t`` depend on data up to ``t`` only.
    """
    import stumpy

    logp = np.log(close.to_numpy(dtype=float))
    n = len(logp)
    out = pd.DataFrame(index=close.index)
    for m in windows:
        mp = stumpy.stump(logp, m)
        left_idx = mp[:, 2].astype(np.int64)  # start of nearest earlier subsequence, -1 if none
        starts = np.arange(len(left_idx))
        disc = np.full(n, np.nan)
        motif_ret = np.full(n, np.nan)
        for s, j in zip(starts, left_idx, strict=False):
            if j < 0:
                continue
            a = logp[s : s + m]
            b = logp[j : j + m]
            sa, sb = a.std(), b.std()
            if sa == 0 or sb == 0:
                continue
            za, zb = (a - a.mean()) / sa, (b - b.mean()) / sb
            disc[s + m - 1] = float(np.sqrt(((za - zb) ** 2).sum()))
            j_end = j + m - 1
            if j_end + horizon <= s + m - 1:  # outcome already known at t
                motif_ret[s + m - 1] = logp[j_end + horizon] - logp[j_end]
        out[f"mp_discord_{m}"] = disc
        out[f"mp_motif_ret_{m}"] = motif_ret
    return out
