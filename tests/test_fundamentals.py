"""Tests for SEC fundamentals parsing and the point-in-time rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_lab.research.fundamentals import (
    SecClient,
    annual_values,
    as_of,
    cik_map,
    company_ratios,
    concept_records,
    earnings_events,
    earnings_reaction,
    reaction_day,
)


def flow(rows):
    """Company-concept JSON for a flow item: rows of (start, end, val, form, filed)."""
    return {
        "units": {
            "USD": [
                {"start": s, "end": e, "val": v, "form": f, "filed": d} for s, e, v, f, d in rows
            ]
        }
    }


def stock(rows):
    """Company-concept JSON for a balance item: rows of (end, val, form, filed)."""
    return {"units": {"USD": [{"end": e, "val": v, "form": f, "filed": d} for e, v, f, d in rows]}}


def sample_company() -> dict[str, pd.DataFrame]:
    docs = {
        "Assets": stock(
            [
                ("2019-12-31", 1000, "10-K", "2020-02-20"),
                ("2020-06-30", 1050, "10-Q", "2020-08-01"),
                ("2020-12-31", 1100, "10-K", "2021-02-20"),
                ("2020-12-31", 1111, "10-K/A", "2021-06-01"),  # restatement: ignored
            ]
        ),
        "NetIncomeLoss": flow(
            [
                ("2020-01-01", "2020-12-31", 110, "10-K", "2021-02-20"),
                ("2020-10-01", "2020-12-31", 30, "10-K", "2021-02-20"),  # a quarter: ignored
            ]
        ),
        "NetCashProvidedByUsedInOperatingActivities": flow(
            [("2020-01-01", "2020-12-31", 150, "10-K", "2021-02-20")]
        ),
        "Revenues": flow([("2020-01-01", "2020-12-31", 900, "10-K", "2021-02-20")]),
        "CostOfRevenue": flow([("2020-01-01", "2020-12-31", 450, "10-K", "2021-02-25")]),
    }
    return {k: concept_records(v) for k, v in docs.items()}


def test_annual_values_keep_full_years_and_first_filing() -> None:
    c = sample_company()
    ni = annual_values(c["NetIncomeLoss"])
    assert ni["val"].tolist() == [110]
    assets = annual_values(c["Assets"])
    assert assets["val"].tolist() == [1000, 1100]  # 10-Q and the restatement are dropped


def test_company_ratios() -> None:
    r = company_ratios(sample_company()).set_index("end")
    row = r.loc["2020-12-31"]
    assert row["gpa"] == pytest.approx((900 - 450) / 1100)
    assert row["roa"] == pytest.approx(110 / 1100)
    assert row["accruals"] == pytest.approx((110 - 150) / 1100)
    assert row["asset_growth"] == pytest.approx(0.1)
    # Usable only when the last input (cost of revenue) was filed.
    assert row["available"] == pd.Timestamp("2021-02-25")


def test_as_of_is_point_in_time_and_drops_stale_values() -> None:
    r = company_ratios(sample_company())
    dates = pd.DatetimeIndex(["2021-02-25", "2021-02-26", "2022-06-30", "2023-01-31"])
    v = as_of(r, dates)
    assert np.isnan(v.loc["2021-02-25", "roa"])  # filed that day: not usable until the next
    assert v.loc["2021-02-26", "roa"] == pytest.approx(0.1)
    assert v.loc["2022-06-30", "roa"] == pytest.approx(0.1)  # 546 days old: still allowed
    assert np.isnan(v.loc["2023-01-31", "roa"])  # over 550 days old: stale


def test_earnings_events_and_reaction_days() -> None:
    subs = [
        {
            "filings": {
                "recent": {
                    "form": ["8-K", "8-K", "10-Q", "8-K"],
                    "items": ["2.02,9.01", "5.02", "", "2.02"],
                    "acceptanceDateTime": [
                        "2024-01-25T21:30:00.000Z",  # 16:30 New York: after the close
                        "2024-02-01T12:00:00.000Z",
                        "2024-02-02T12:00:00.000Z",
                        "2024-04-25T11:00:00.000Z",  # 07:00 New York: before the open
                    ],
                }
            }
        }
    ]
    stamps = earnings_events(subs)
    assert len(stamps) == 2
    cal = pd.bdate_range("2024-01-01", "2024-05-31")
    days = reaction_day(stamps, cal)
    assert [str(d.date()) for d in days] == ["2024-01-26", "2024-04-25"]


def test_earnings_reaction_is_market_adjusted_and_known_after_the_window() -> None:
    cal = pd.bdate_range("2024-01-01", periods=10)
    close = pd.Series(100.0, index=cal)
    close.iloc[5:] = 110.0  # +10% on day 5
    market = pd.Series(100.0, index=cal)
    market.iloc[5:] = 102.0  # market +2%
    r = earnings_reaction(close, market, pd.DatetimeIndex([cal[5]]))
    assert list(r.index) == [cal[6]]  # known at the close of the day after the event
    assert r.iloc[0] == pytest.approx(0.08)


def test_cik_map_and_user_agent_rule(tmp_path) -> None:
    m = cik_map(
        {"0": {"cik_str": 320193, "ticker": "AAPL"}, "1": {"cik_str": 1067983, "ticker": "BRK.B"}}
    )
    assert m == {"AAPL": 320193, "BRK-B": 1067983}
    with pytest.raises(RuntimeError, match="contact email"):
        SecClient("trading-lab", tmp_path)
    client = SecClient("Name name@example.com", tmp_path)
    (tmp_path / "x.json").write_text('{"a": 1}')
    (tmp_path / "y.json").write_text("404")
    assert client.get_json("http://unused", "x.json") == {"a": 1}  # served from the cache
    assert client.get_json("http://unused", "y.json") is None


def test_company_with_missing_items_still_gets_the_ratios_it_has() -> None:
    """A bank: assets and net income, but no gross profit or operating cash flow items."""
    c = sample_company()
    bank = {"Assets": c["Assets"], "NetIncomeLoss": c["NetIncomeLoss"]}
    r = company_ratios(bank)
    row = r.set_index("end").loc["2020-12-31"]
    assert row["roa"] == pytest.approx(0.1) and np.isnan(row["gpa"])
    assert row["available"] == pd.Timestamp("2021-02-20")
    v = as_of(r, pd.DatetimeIndex(["2021-03-01"]))
    assert v.iloc[0]["roa"] == pytest.approx(0.1) and np.isnan(v.iloc[0]["accruals"])
