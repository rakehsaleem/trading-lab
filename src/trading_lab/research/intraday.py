"""
Intraday data (Alpaca, free plan) and the intraday strategies of the intraday study.

Data: SPY minute bars and daily bars from Alpaca's consolidated (SIP) feed since 2016,
adjusted for splits and dividends, plus the exchange calendar (session open and close,
including half days). Saved once per month in ``data/intraday`` (git-ignored), so an
interrupted download resumes where it stopped.

Fills: "open" and "close" are the official daily open and close (the opening and closing
auctions, which market-on-open and market-on-close orders get), taken from the Yahoo snapshot
of the first study, because Alpaca's daily close sometimes includes after-hours trades. Fills
during the day use the open of the Alpaca minute bar at that time.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import get_project_root

MARKET_TZ = "America/New_York"
FIRST_DAY = dt.date(2016, 1, 1)


def intraday_dir() -> Path:
    return get_project_root() / "data" / "intraday"


# --- download -------------------------------------------------------------------------------


def _clients():
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.trading.client import TradingClient

    from ..agent.config import load_credentials, load_env

    creds = load_credentials(load_env())
    return (
        StockHistoricalDataClient(creds.api_key, creds.secret_key),
        TradingClient(creds.api_key, creds.secret_key, paper=True),
    )


def _bars(client, symbol: str, timeframe, start: dt.datetime, end: dt.datetime) -> pd.DataFrame:
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest

    df = client.get_stock_bars(
        StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=timeframe,
            start=start,
            end=end,
            adjustment=Adjustment.ALL,
            feed=DataFeed.SIP,
        )
    ).df
    if df.empty:
        return df
    df = df.reset_index().drop(columns="symbol")
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def snapshot(
    symbol: str = "SPY", last_day: dt.date | None = None, log: Callable[[str], None] = print
) -> None:
    """Download calendar, daily bars and minute bars month by month (resumable)."""
    from alpaca.data.timeframe import TimeFrame
    from alpaca.trading.requests import GetCalendarRequest

    data, trading = _clients()
    d = intraday_dir()
    (d / "minute").mkdir(parents=True, exist_ok=True)
    last_day = last_day or dt.date.today() - dt.timedelta(days=1)

    cal = trading.get_calendar(GetCalendarRequest(start=FIRST_DAY, end=last_day))
    pd.DataFrame(
        {
            "date": [c.date for c in cal],
            "open": [c.open.strftime("%H:%M") for c in cal],
            "close": [c.close.strftime("%H:%M") for c in cal],
        }
    ).to_csv(d / "calendar.csv", index=False)

    start = dt.datetime.combine(FIRST_DAY, dt.time())
    end = dt.datetime.combine(last_day + dt.timedelta(days=1), dt.time())
    _bars(data, symbol, TimeFrame.Day, start, end).to_csv(d / f"{symbol}_daily.csv", index=False)

    months = pd.period_range(FIRST_DAY, last_day, freq="M")
    for m in months:
        path = d / "minute" / f"{symbol}_{m}.csv.gz"
        if path.exists() and m != months[-1]:
            continue
        s = dt.datetime.combine(m.start_time.date(), dt.time())
        e = min(dt.datetime.combine(m.end_time.date() + dt.timedelta(days=1), dt.time()), end)
        df = _bars(data, symbol, TimeFrame.Minute, s, e)
        df.to_csv(path, index=False, compression="gzip")
        log(f"  {m}: {len(df)} minute bars")
    log(f"saved {len(months)} months of {symbol} minute bars to {d}")


def file_hashes() -> dict[str, str]:
    d = intraday_dir()
    h = hashlib.sha256()
    for p in sorted((d / "minute").glob("*.csv.gz")):
        h.update(p.read_bytes())
    from . import study_data

    out = {"minute/*": h.hexdigest()[:16]}
    out |= {f"study/{k}": v for k, v in study_data.file_hashes().items() if k == "SPY.csv"}
    for name in ("calendar.csv",):
        p = d / name
        if p.exists():
            out[name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    return out


# --- loading --------------------------------------------------------------------------------


def load(symbol: str = "SPY") -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns ``(days, minutes)``.

    ``days``: one row per session (index = date) with official open/close, the session's
    open and close times, and ``prev_close``.
    ``minutes``: regular-session minute bars with a ``date`` column and ``t`` = minutes since
    the session open.
    """
    from . import study_data

    d = intraday_dir()
    cal = pd.read_csv(d / "calendar.csv", parse_dates=["date"]).set_index("date")
    # Official open and close (auction prices) from the Yahoo snapshot of the first study:
    # Alpaca's daily close includes after-hours trades on some days (see PLAN.md, data note).
    daily = study_data._read(symbol)
    daily.index = pd.DatetimeIndex(study_data.trading_date(daily["time"]))
    days = daily[["open", "close"]].join(cal, rsuffix="_time", how="inner")
    days = days.rename(columns={"open_time": "session_open", "close_time": "session_close"})
    days["prev_close"] = days["close"].shift(1)

    frames = [pd.read_csv(p) for p in sorted((d / "minute").glob(f"{symbol}_*.csv.gz"))]
    m = pd.concat(frames, ignore_index=True)
    ts = pd.to_datetime(m["timestamp"], utc=True).dt.tz_convert(MARKET_TZ)
    m["date"] = ts.dt.tz_localize(None).dt.normalize()
    m["clock"] = ts.dt.strftime("%H:%M")
    m = m.merge(days[["session_open", "session_close"]], left_on="date", right_index=True)
    m = m[(m["clock"] >= m["session_open"]) & (m["clock"] < m["session_close"])]
    hm = m["clock"].str.split(":", expand=True).astype(int)
    so = m["session_open"].str.split(":", expand=True).astype(int)
    m["t"] = (hm[0] - so[0]) * 60 + (hm[1] - so[1])
    m = m.drop_duplicates(["date", "t"]).sort_values(["date", "t"]).reset_index(drop=True)
    # The two sources adjust for dividends differently (an offset of up to ~1% that changes
    # slowly over the years and is constant within a day). Rescale each day's minute prices so
    # the first minute matches the official open: moves within the day are unchanged.
    first = m.groupby("date")["open"].transform("first")
    factor = m["date"].map(days["open"]) / first
    for col in ("open", "high", "low", "close"):
        m[col] = m[col] * factor
    return days, m[["date", "t", "clock", "open", "high", "low", "close", "volume"]]


def session_length(days: pd.DataFrame) -> pd.Series:
    def minutes(s: pd.Series) -> pd.Series:
        hm = s.str.split(":", expand=True).astype(int)
        return hm[0] * 60 + hm[1]

    return minutes(days["session_close"]) - minutes(days["session_open"])


# --- strategies: each returns one net return per session (index = date) ---------------------


def _price_at(minutes: pd.DataFrame, t: pd.Series) -> pd.Series:
    """Open of the minute bar at ``t`` minutes after the open, per date (NaN if missing)."""
    key = pd.MultiIndex.from_arrays([t.index, t.to_numpy()])
    px = minutes.set_index(["date", "t"])["open"]
    return pd.Series(px.reindex(key).to_numpy(), index=t.index)


def overnight(days: pd.DataFrame, cost: float) -> pd.Series:
    """Buy at the close, sell at the next open: return earned on the morning of each date."""
    return days["open"] / days["prev_close"] - 1 - 2 * cost


def intraday_hold(days: pd.DataFrame, cost: float) -> pd.Series:
    """Buy at the open, sell at the close."""
    return days["close"] / days["open"] - 1 - 2 * cost


def intraday_momentum(days: pd.DataFrame, minutes: pd.DataFrame, cost: float) -> pd.Series:
    """
    Long the last 30 minutes when the first 30 minutes were up (Gao, Han, Li and Zhou 2018).

    Signal: previous close to the price 30 minutes after the open. Entry: the minute bar 30
    minutes before the session close; exit: the official close.
    """
    first = _price_at(minutes, pd.Series(30, index=days.index))
    signal = first / days["prev_close"] - 1
    entry = _price_at(minutes, session_length(days) - 30)
    ret = days["close"] / entry - 1 - 2 * cost
    return ret.where(signal > 0, 0.0).where(entry.notna() & first.notna(), 0.0)


def opening_range_breakout(days: pd.DataFrame, minutes: pd.DataFrame, cost: float) -> pd.Series:
    """
    Buy when price first trades above the first 30 minutes' high; sell at the close.

    The breakout is the first bar after the range whose high exceeds the range high; the fill
    is the range high itself (a buy-stop order), or the bar's open if it gapped above it.
    """
    rng = minutes[minutes["t"] < 30].groupby("date")["high"].max()
    later = minutes[minutes["t"] >= 30].join(rng.rename("range_high"), on="date")
    broke = later[later["high"] > later["range_high"]].groupby("date").first()
    fill = np.maximum(broke["open"], broke["range_high"])
    ret = (days["close"].reindex(fill.index) / fill - 1 - 2 * cost).reindex(days.index)
    return ret.fillna(0.0)


def gap_down_fade(days: pd.DataFrame, cost: float, threshold: float = -0.005) -> pd.Series:
    """Buy at the open after a gap down of more than 0.5%; sell at the close."""
    gap = days["open"] / days["prev_close"] - 1
    return (days["close"] / days["open"] - 1 - 2 * cost).where(gap < threshold, 0.0)


def buy_and_hold(days: pd.DataFrame) -> pd.Series:
    r = days["close"] / days["prev_close"] - 1
    return r.fillna(days["close"] / days["open"] - 1)  # no previous close: bought at the open
