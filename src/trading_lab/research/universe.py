"""
Point-in-time S&P 500 universe and a frozen price snapshot for the stock-selection study.

Membership comes from the free dataset at github.com/fja05680/sp500 (index members on each
change date since 1996). Prices come from Yahoo Finance, which only has stocks that still
trade: members that were later acquired, went bankrupt or changed symbol are mostly
missing. That is survivorship bias. ``coverage`` measures it and the study plan says how
results are corrected for it.

Ticker conventions:

- Up to 2019-01-11 the original file is used. A symbol that no longer referred to the
  same company by 2019 carries an ``-YYYYMM`` suffix (e.g. ``AAL-199702``). Suffixed
  members are never matched to Yahoo prices, because the plain symbol may now belong to a
  different company.
- After that, the updated file is used, where symbols are plain. Renames after 2019 (e.g.
  ``FB`` to ``META``) are linked by ``KNOWN_RENAMES``.
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path

import pandas as pd

from ..paths import get_project_root

REPO_RAW = "https://raw.githubusercontent.com/fja05680/sp500/master/"
ORIGINAL_FILE = "S&P 500 Historical Components & Changes.csv"
UPDATED_FILE = "S&P 500 Historical Components & Changes (Updated).csv"
ORIGINAL_END = pd.Timestamp("2019-01-11")
SUFFIX = re.compile(r"-\d{6}$")


def stock_dir() -> Path:
    return get_project_root() / "data" / "stocks"


def yahoo_symbol(ticker: str) -> str:
    """``BRK.B`` -> ``BRK-B`` (Yahoo's convention for share classes)."""
    return ticker.replace(".", "-")


def is_ended(ticker: str) -> bool:
    return bool(SUFFIX.search(ticker))


# --- membership ------------------------------------------------------------------------------


def download_membership(directory: Path | None = None) -> dict[str, Path]:
    import urllib.parse
    import urllib.request

    directory = directory or stock_dir()
    directory.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, name in (("original", ORIGINAL_FILE), ("updated", UPDATED_FILE)):
        path = directory / f"membership_{key}.csv"
        url = REPO_RAW + urllib.parse.quote(name)
        with urllib.request.urlopen(url, timeout=60) as resp:
            path.write_bytes(resp.read())
        out[key] = path
    return out


def load_membership_rows(directory: Path | None = None) -> pd.Series:
    """Index members on each change date: Series of ``set[str]`` indexed by date."""
    directory = directory or stock_dir()
    orig = pd.read_csv(directory / "membership_original.csv", parse_dates=["date"])
    upd = pd.read_csv(directory / "membership_updated.csv", parse_dates=["date"])
    rows = pd.concat(
        [orig[orig["date"] <= ORIGINAL_END], upd[upd["date"] > ORIGINAL_END]], ignore_index=True
    )
    rows = rows.sort_values("date").drop_duplicates("date", keep="last")
    return pd.Series(
        [frozenset(t.strip() for t in s.split(",") if t.strip()) for s in rows["tickers"]],
        index=pd.DatetimeIndex(rows["date"]),
    )


def membership_matrix(rows: pd.Series, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Boolean (date x ticker) matrix: True when the ticker was in the index on that date.

    A change row dated D applies from D onward (as-of join). Dates before the first row
    have no members.
    """
    tickers = sorted(set().union(*rows.tolist()))
    col = {t: i for i, t in enumerate(tickers)}
    import numpy as np

    pos = rows.index.searchsorted(dates, side="right") - 1
    out = np.zeros((len(dates), len(tickers)), dtype=bool)
    for r in np.unique(pos[pos >= 0]):
        idx = [col[t] for t in rows.iloc[r]]
        out[np.ix_(np.flatnonzero(pos == r), idx)] = True
    return pd.DataFrame(out, index=dates, columns=tickers)


# Symbol changes of continuing companies after 2019 (the original file already handles
# earlier ones). Yahoo keeps the company's whole history under its current symbol.
# Pairs marked "inferred" were not checked against a public record: the old symbol has no
# Yahoo data, the new one replaced it in the index on the same day, and the company was not
# acquired. Every other symbol with no Yahoo data is treated as missing.
KNOWN_RENAMES = {
    "HRS": "LHX",  # Harris -> L3Harris (2019)
    "TMK": "GL",  # Torchmark -> Globe Life (2019)
    "BHGE": "BKR",  # Baker Hughes (2019)
    "JEC": "J",  # Jacobs (2019)
    "HCP": "PEAK",  # Healthpeak (2019), then PEAK -> DOC below
    "CBS": "PSKY",  # CBS -> ViacomCBS (VIAC) -> Paramount (PARA) -> Paramount Skydance
    "VIAC": "PSKY",
    "PARA": "PSKY",
    "UTX": "RTX",  # United Technologies -> Raytheon Technologies (2020)
    "CTL": "LUMN",  # CenturyLink -> Lumen (2020)
    "WLTW": "WTW",  # Willis Towers Watson (2022)
    "FB": "META",  # Meta Platforms (2022)
    "BLL": "BALL",  # Ball (2022)
    "ANTM": "ELV",  # Anthem -> Elevance (2022)
    "NLOK": "GEN",  # NortonLifeLock -> Gen Digital (2022)
    "PKI": "RVTY",  # PerkinElmer -> Revvity (2023)
    "RE": "EG",  # Everest Re -> Everest Group (2023)
    "ABC": "COR",  # AmerisourceBergen -> Cencora (2023)
    "PEAK": "DOC",  # Healthpeak (2024)
    "FLT": "CPAY",  # FleetCor -> Corpay (2024)
    "FI": "FISV",  # Fiserv (inferred)
    "MMC": "MRSH",  # Marsh McLennan (inferred)
    "BK": "BNY",  # BNY Mellon (inferred)
}


def price_column(ticker: str, available: set[str]) -> str | None:
    """Yahoo price column for an index-membership symbol, or None if it has no prices."""
    if is_ended(ticker):
        return None
    if ticker in available:
        return ticker
    new = KNOWN_RENAMES.get(ticker)
    return new if new in available else None


def member_prices(
    rows: pd.Series, prices: dict[str, pd.DataFrame]
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Point-in-time membership and prices on one set of columns (Yahoo symbols).

    Returns ``(members, prices)``: ``members`` is True when that company was in the index on
    that date. A renamed company keeps one column under its current symbol.
    """
    close = prices["close"]
    available = set(close.columns[close.notna().any()])
    m = membership_matrix(rows, close.index)
    members = pd.DataFrame(False, index=close.index, columns=sorted(available))
    for ticker in m.columns:
        col = price_column(ticker, available)
        if col is not None:
            members[col] |= m[ticker]
    members = members.loc[:, members.any()]
    return members, {f: p.reindex(columns=members.columns) for f, p in prices.items()}


def coverage(rows: pd.Series, dates: pd.DatetimeIndex, available: set[str]) -> pd.Series:
    """Share of index members on each date that have a Yahoo price on that date."""
    m = membership_matrix(rows, dates)
    has = pd.Series({t: price_column(t, available) is not None for t in m.columns})
    return (m & has).sum(axis=1) / m.sum(axis=1)


# --- prices ---------------------------------------------------------------------------------


def download_prices(
    tickers: list[str],
    start: str = "1997-01-01",
    chunk: int = 60,
    log: callable = print,
) -> dict[str, pd.DataFrame]:
    """Daily adjusted open/close/volume from Yahoo for ``tickers`` (wide frames)."""
    import yfinance as yf

    fields: dict[str, list[pd.DataFrame]] = {"open": [], "close": [], "volume": []}
    for i in range(0, len(tickers), chunk):
        batch = tickers[i : i + chunk]
        symbols = [yahoo_symbol(t) for t in batch]
        for attempt in range(3):
            try:
                df = yf.download(
                    symbols,
                    start=start,
                    auto_adjust=True,
                    group_by="column",
                    threads=True,
                    progress=False,
                )
                break
            except Exception as exc:  # noqa: BLE001 - retry transient network errors
                log(f"  batch {i // chunk}: attempt {attempt + 1} failed: {exc}")
                time.sleep(5 * (attempt + 1))
        else:
            continue
        rename = dict(zip(symbols, batch, strict=True))
        for f, col in (("open", "Open"), ("close", "Close"), ("volume", "Volume")):
            part = df[col] if isinstance(df.columns, pd.MultiIndex) else df[[col]]
            if not isinstance(df.columns, pd.MultiIndex):
                part.columns = symbols[:1]
            fields[f].append(part.rename(columns=rename))
        got = int(df["Close"].notna().any().sum()) if isinstance(df.columns, pd.MultiIndex) else 1
        log(f"  batch {i // chunk + 1}/{-(-len(tickers) // chunk)}: {got}/{len(batch)} with data")
    out = {}
    for f, parts in fields.items():
        wide = pd.concat(parts, axis=1)
        wide.index = pd.DatetimeIndex(wide.index).tz_localize(None).normalize()
        out[f] = wide.loc[:, ~wide.columns.duplicated()].sort_index()
    return out


def snapshot(directory: Path | None = None, log: callable = print) -> None:
    """Download membership and prices once into ``data/stocks`` (git-ignored)."""
    directory = directory or stock_dir()
    if (directory / "close.csv.gz").exists():
        log(f"snapshot already exists in {directory}; delete it to refresh")
        return
    download_membership(directory)
    rows = load_membership_rows(directory)
    tickers = sorted(t for t in set().union(*rows.tolist()) if not is_ended(t))
    log(f"{len(tickers)} symbols to download (ended symbols skipped)")
    prices = download_prices(tickers, log=log)
    for f, wide in prices.items():
        wide.to_csv(directory / f"{f}.csv.gz", compression="gzip", float_format="%.6g")
    log(f"saved {', '.join(prices)} for {prices['close'].shape[1]} symbols to {directory}")


def load_prices(directory: Path | None = None) -> dict[str, pd.DataFrame]:
    directory = directory or stock_dir()
    return {
        f: pd.read_csv(directory / f"{f}.csv.gz", index_col=0, parse_dates=True)
        for f in ("open", "close", "volume")
    }


def file_hashes(directory: Path | None = None) -> dict[str, str]:
    directory = directory or stock_dir()
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        for p in sorted(directory.glob("*"))
        if p.is_file()
    }
