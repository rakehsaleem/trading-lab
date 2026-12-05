"""
Company fundamentals and earnings dates from SEC EDGAR, point in time.

Sources (all free, from the SEC):

- ``company_tickers.json``: ticker -> CIK (the SEC's company id).
- XBRL "company concept" API: every reported value of one accounting item for one company,
  with the period it covers and the date it was **filed**.
- "submissions" API: every filing, with its exact acceptance time; 8-K filings with item 2.02
  ("Results of Operations") are earnings releases.

The SEC asks automated clients to identify themselves with a contact email in the User-Agent
header. Set ``SEC_USER_AGENT`` (in ``.env`` or the environment), e.g.
``"Your Name your.email@example.com"``. Nothing is downloaded without it.

Point-in-time rule: a reported value is usable from the trading day **after** it was filed
(the first filing for each period; later restatements are ignored). An earnings release
accepted after 16:00 New York time moves the price on the next trading day.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..paths import get_project_root

MARKET_TZ = "America/New_York"
SEC_DATA = "https://data.sec.gov"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
MIN_INTERVAL = 0.125  # at most 8 requests a second (the SEC's limit is 10)

# Accounting items (us-gaap tags) fixed in experiments/fundamentals/PLAN.md.
CONCEPTS = [
    "Assets",
    "NetIncomeLoss",
    "NetCashProvidedByUsedInOperatingActivities",
    "GrossProfit",
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
    "CostOfRevenue",
    "CostOfGoodsAndServicesSold",
    "CostOfGoodsSold",
]
REVENUE_TAGS = [
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
]
COST_TAGS = ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"]


def fundamentals_dir() -> Path:
    return get_project_root() / "data" / "fundamentals"


# --- download -------------------------------------------------------------------------------


class SecClient:
    """Polite, cached HTTP client for SEC data (one file per URL, so downloads resume)."""

    def __init__(self, user_agent: str, cache: Path) -> None:
        if not user_agent or "@" not in user_agent:
            raise RuntimeError(
                "SEC_USER_AGENT must name you and give a contact email, e.g. "
                "'Your Name you@example.com' (the SEC's rule for automated access)"
            )
        self.user_agent = user_agent
        self.cache = cache
        self._last = 0.0

    def get_json(self, url: str, name: str) -> Any | None:
        path = self.cache / name
        if path.exists():
            text = path.read_text(encoding="utf-8")
            return None if text == "404" else json.loads(text)
        wait = MIN_INTERVAL - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                path.write_text("404", encoding="utf-8")  # remember: this company has no such item
                return None
            raise
        path.write_text(body, encoding="utf-8")
        return json.loads(body)


def sec_user_agent() -> str:
    from ..agent.config import load_env

    return os.environ.get("SEC_USER_AGENT") or load_env().get("SEC_USER_AGENT", "")


def snapshot(tickers: list[str], log: Callable[[str], None] = print) -> None:
    """Download the ticker map, the CONCEPTS and the filing lists for ``tickers`` (resumable)."""
    client = SecClient(sec_user_agent(), fundamentals_dir() / "raw")
    mapping = client.get_json(TICKER_MAP_URL, "company_tickers.json")
    ciks = cik_map(mapping)
    missing = [t for t in tickers if t not in ciks]
    log(f"{len(tickers) - len(missing)}/{len(tickers)} tickers have a CIK; missing: {missing[:20]}")
    for i, t in enumerate(tickers):
        if t not in ciks:
            continue
        cik = ciks[t]
        sub = client.get_json(f"{SEC_DATA}/submissions/CIK{cik:010d}.json", f"sub/{cik}.json")
        for extra in (sub or {}).get("filings", {}).get("files", []):
            client.get_json(f"{SEC_DATA}/submissions/{extra['name']}", f"sub/{extra['name']}")
        for c in CONCEPTS:
            client.get_json(
                f"{SEC_DATA}/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{c}.json",
                f"concept/{cik}/{c}.json",
            )
        if (i + 1) % 25 == 0:
            log(f"  {i + 1}/{len(tickers)} companies")
    log("fundamentals snapshot complete")


# --- parsing --------------------------------------------------------------------------------


def cik_map(mapping: dict[str, Any]) -> dict[str, int]:
    """SEC ``company_tickers.json`` -> {ticker in Yahoo style: CIK}."""
    out = {}
    for row in mapping.values():
        out[str(row["ticker"]).upper().replace(".", "-")] = int(row["cik_str"])
    return out


def concept_records(doc: dict[str, Any] | None) -> pd.DataFrame:
    """All USD values of one concept: columns start, end, val, form, filed."""
    cols = ["start", "end", "val", "form", "filed"]
    if not doc:
        return pd.DataFrame(columns=cols)
    rows = doc.get("units", {}).get("USD", [])
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=cols)
    if "start" not in df:
        df["start"] = pd.NaT
    df = df[cols].copy()
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    return df


def annual_values(records: pd.DataFrame) -> pd.DataFrame:
    """
    One value per fiscal year (flows over 330-400 days, or year-end balances from 10-K
    filings), keeping the first filing for each period end: columns end, filed, val.
    """
    if records.empty:
        return pd.DataFrame(columns=["end", "filed", "val"])
    r = records
    if r["start"].notna().any():
        days = (r["end"] - r["start"]).dt.days
        r = r[(days >= 330) & (days <= 400)]
    else:
        r = r[r["form"].astype(str).str.startswith("10-K")]
    r = r.sort_values(["end", "filed"]).drop_duplicates("end", keep="first")
    return r[["end", "filed", "val"]].reset_index(drop=True)


def combine_tags(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """First available tag per period end, in the given order of preference."""
    parts = [f.assign(_rank=i) for i, f in enumerate(frames) if not f.empty]
    if not parts:
        return pd.DataFrame(columns=["end", "filed", "val"])
    df = pd.concat(parts).sort_values(["end", "_rank"]).drop_duplicates("end", keep="first")
    return df[["end", "filed", "val"]].reset_index(drop=True)


def company_ratios(concepts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Annual ratios for one company, each dated by when all its inputs were filed.

    Columns: end, available (the last input's filing date), gpa, roa, accruals, asset_growth.
    """
    a = annual_values(concepts.get("Assets", pd.DataFrame())).set_index("end")
    ni = annual_values(concepts.get("NetIncomeLoss", pd.DataFrame())).set_index("end")
    ocf = annual_values(
        concepts.get("NetCashProvidedByUsedInOperatingActivities", pd.DataFrame())
    ).set_index("end")
    gp = annual_values(concepts.get("GrossProfit", pd.DataFrame()))
    rev = combine_tags([annual_values(concepts.get(t, pd.DataFrame())) for t in REVENUE_TAGS])
    cost = combine_tags([annual_values(concepts.get(t, pd.DataFrame())) for t in COST_TAGS])
    derived = rev.merge(cost, on="end", suffixes=("_r", "_c"))
    derived = pd.DataFrame(
        {
            "end": derived["end"],
            "filed": derived[["filed_r", "filed_c"]].max(axis=1),
            "val": derived["val_r"] - derived["val_c"],
        }
    )
    gross = combine_tags([gp, derived]).set_index("end")
    if a.empty:
        return pd.DataFrame(columns=["end", "available", "gpa", "roa", "accruals", "asset_growth"])

    out = pd.DataFrame(index=a.index)
    out["assets"] = a["val"]
    filed = [a["filed"]]
    out["gpa"] = gross["val"].reindex(out.index) / out["assets"]
    out["roa"] = ni["val"].reindex(out.index) / out["assets"]
    out["accruals"] = (ni["val"] - ocf["val"]).reindex(out.index) / out["assets"]
    for s in (gross, ni, ocf):
        filed.append(s["filed"].reindex(out.index))
    # Asset growth vs the balance about one year earlier (330-400 days).
    prev = a["val"].copy()
    prev.index = prev.index + pd.Timedelta(days=365)
    prev = prev.reindex(out.index, method="nearest", tolerance=pd.Timedelta(days=35))
    out["asset_growth"] = out["assets"] / prev - 1
    filed_dates = pd.concat([pd.to_datetime(f) for f in filed], axis=1)
    out["available"] = filed_dates.max(axis=1)  # NaT inputs are skipped
    out = out[out["assets"] > 0].reset_index()
    return out[["end", "available", "gpa", "roa", "accruals", "asset_growth"]]


def as_of(ratios: pd.DataFrame, dates: pd.DatetimeIndex, max_age_days: int = 550) -> pd.DataFrame:
    """
    The latest annual ratios usable on each date: filed before the date, and for a fiscal
    year that ended at most ``max_age_days`` earlier (so stale data is not used).
    """
    cols = ["gpa", "roa", "accruals", "asset_growth"]
    if ratios.empty:
        return pd.DataFrame(np.nan, index=dates, columns=cols)
    r = ratios.assign(
        available=pd.to_datetime(ratios["available"]), end=pd.to_datetime(ratios["end"])
    )
    r = r.dropna(subset=["available"]).sort_values("available")
    r = r.assign(usable=r["available"] + pd.Timedelta(days=1))
    left = pd.DataFrame({"date": dates})
    merged = pd.merge_asof(left, r, left_on="date", right_on="usable", direction="backward")
    stale = (merged["date"] - merged["end"]).dt.days > max_age_days
    merged.loc[stale, cols] = np.nan
    return merged.set_index("date")[cols]


def earnings_events(submissions: list[dict[str, Any]]) -> pd.Series:
    """
    Price-reaction dates of earnings releases (8-K item 2.02), from one company's filing lists.

    An 8-K accepted after 16:00 New York time (or on a weekend) affects the next trading day;
    the caller maps the returned timestamps onto the trading calendar.
    """
    stamps = []
    for doc in submissions:
        block = doc.get("filings", {}).get("recent", doc)
        for form, items, accepted in zip(
            block.get("form", []),
            block.get("items", []),
            block.get("acceptanceDateTime", []),
            strict=False,
        ):
            if form in ("8-K", "8-K/A") and "2.02" in str(items):
                stamps.append(pd.Timestamp(accepted).tz_convert(MARKET_TZ))
    return pd.Series(sorted(set(stamps)), dtype="datetime64[ns, America/New_York]")


def reaction_day(stamps: pd.Series, calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Trading day on which each release first affects the price."""
    day = stamps.dt.tz_localize(None).dt.normalize()
    after_close = stamps.dt.hour >= 16
    pos = calendar.searchsorted(day, side="left")
    pos = np.where(
        after_close | ~pd.Index(day).isin(calendar), calendar.searchsorted(day, "right"), pos
    )
    pos = pos[pos < len(calendar)]
    return calendar[pos].unique()


def earnings_reaction(close: pd.Series, market: pd.Series, events: pd.DatetimeIndex) -> pd.Series:
    """
    Market-adjusted return over the 3 trading days around each event (day before to day
    after): the stock's return minus the market's. Indexed by the last day of the window,
    which is when the value becomes known.
    """
    cal = close.index
    out = {}
    for ev in events:
        i = cal.get_loc(ev)
        if i < 2 or i + 1 >= len(cal):
            continue
        a, b = cal[i - 2], cal[i + 1]
        if np.isnan(close[a]) or np.isnan(close[b]):
            continue
        out[b] = (close[b] / close[a] - 1) - (market[b] / market[a] - 1)
    return pd.Series(out, dtype=float)
