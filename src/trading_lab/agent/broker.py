"""
Broker interface, the Alpaca implementation, and an in-memory simulator.

The runner talks only to the small ``Broker`` protocol, so it can be tested
against ``SimBroker`` without network access or an account.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Protocol

import pandas as pd

from .config import Credentials

MARKET_TZ = "America/New_York"


@dataclass(frozen=True)
class Account:
    equity: float
    last_equity: float  # equity at the previous close
    cash: float
    status: str
    trading_blocked: bool


@dataclass(frozen=True)
class Clock:
    now: pd.Timestamp  # tz-aware
    is_open: bool
    next_open: pd.Timestamp
    next_close: pd.Timestamp


@dataclass(frozen=True)
class OrderResult:
    id: str
    client_order_id: str
    symbol: str
    side: str
    qty: int
    time_in_force: str
    status: str


class Broker(Protocol):
    name: str
    paper: bool

    def account(self) -> Account: ...
    def clock(self) -> Clock: ...
    def previous_trading_day(self, day: dt.date) -> dt.date: ...
    def position_qty(self, symbol: str) -> float: ...
    def open_orders(self, symbol: str) -> list[dict[str, Any]]: ...
    def submit_market_order(
        self, symbol: str, qty: int, side: str, time_in_force: str, client_order_id: str
    ) -> OrderResult: ...
    def equity_history(self, start: dt.date) -> pd.Series: ...
    def closed_orders(self, symbol: str, start: dt.date) -> list[dict[str, Any]]: ...


def _ts(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts if ts.tzinfo is not None else ts.tz_localize("UTC")


class AlpacaBroker:
    """Alpaca Trading API (paper or live) via ``alpaca-py``."""

    name = "alpaca"

    def __init__(self, credentials: Credentials) -> None:
        try:
            from alpaca.trading.client import TradingClient
        except ImportError as exc:  # pragma: no cover - depends on the optional extra
            raise RuntimeError("alpaca-py is not installed: pip install -e '.[agent]'") from exc
        self.paper = credentials.paper
        self._client = TradingClient(
            credentials.api_key, credentials.secret_key, paper=credentials.paper
        )

    def account(self) -> Account:
        a = self._client.get_account()
        return Account(
            equity=float(a.equity),
            last_equity=float(a.last_equity),
            cash=float(a.cash),
            status=str(getattr(a.status, "value", a.status)),
            trading_blocked=bool(a.trading_blocked or a.account_blocked),
        )

    def clock(self) -> Clock:
        c = self._client.get_clock()
        return Clock(_ts(c.timestamp), bool(c.is_open), _ts(c.next_open), _ts(c.next_close))

    def previous_trading_day(self, day: dt.date) -> dt.date:
        from alpaca.trading.requests import GetCalendarRequest

        days = self._client.get_calendar(
            GetCalendarRequest(start=day - dt.timedelta(days=14), end=day - dt.timedelta(days=1))
        )
        if not days:
            raise RuntimeError(f"no trading days found before {day}")
        return max(d.date for d in days)

    def position_qty(self, symbol: str) -> float:
        from alpaca.common.exceptions import APIError

        try:
            return float(self._client.get_open_position(symbol).qty)
        except APIError as exc:
            if getattr(exc, "status_code", None) == 404 or "position does not exist" in str(exc):
                return 0.0
            raise

    def open_orders(self, symbol: str) -> list[dict[str, Any]]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        orders = self._client.get_orders(
            GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[symbol])
        )
        return [
            {
                "id": str(o.id),
                "side": str(o.side.value),
                "qty": str(o.qty),
                "status": str(getattr(o.status, "value", o.status)),
            }
            for o in orders
        ]

    def submit_market_order(
        self, symbol: str, qty: int, side: str, time_in_force: str, client_order_id: str
    ) -> OrderResult:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        order = self._client.submit_order(
            MarketOrderRequest(
                symbol=symbol,
                qty=qty,
                side=OrderSide(side),
                time_in_force=TimeInForce(time_in_force),
                client_order_id=client_order_id,
            )
        )
        return OrderResult(
            id=str(order.id),
            client_order_id=str(order.client_order_id),
            symbol=symbol,
            side=side,
            qty=qty,
            time_in_force=time_in_force,
            status=str(getattr(order.status, "value", order.status)),
        )

    def equity_history(self, start: dt.date) -> pd.Series:
        """Daily closing equity from ``start`` (dates in New York time)."""
        from alpaca.trading.requests import GetPortfolioHistoryRequest

        h = self._client.get_portfolio_history(
            GetPortfolioHistoryRequest(
                start=dt.datetime.combine(start, dt.time()),
                end=dt.datetime.now(dt.timezone.utc).replace(tzinfo=None),  # else a default window
                timeframe="1D",
            )
        )
        idx = pd.to_datetime(h.timestamp, unit="s", utc=True).tz_convert(MARKET_TZ)
        return pd.Series(
            [float(e or 0.0) for e in h.equity], index=idx.tz_localize(None).normalize()
        )

    def closed_orders(self, symbol: str, start: dt.date) -> list[dict[str, Any]]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        orders = self._client.get_orders(
            GetOrdersRequest(
                status=QueryOrderStatus.CLOSED,
                symbols=[symbol],
                after=dt.datetime.combine(start, dt.time()),
                limit=500,
            )
        )
        return [
            {
                "client_order_id": str(o.client_order_id),
                "side": str(o.side.value),
                "qty": float(o.qty or 0),
                "filled_qty": float(o.filled_qty or 0),
                "filled_avg_price": float(o.filled_avg_price) if o.filled_avg_price else None,
                "filled_at": o.filled_at.isoformat() if o.filled_at else None,
                "status": str(getattr(o.status, "value", o.status)),
            }
            for o in orders
        ]


@dataclass
class SimBroker:
    """In-memory broker for tests and offline rehearsal. Orders are recorded, not filled."""

    now: pd.Timestamp
    is_open: bool = False
    equity: float = 100_000.0
    last_equity: float = 100_000.0
    cash: float = 100_000.0
    positions: dict[str, float] = field(default_factory=dict)
    pending: list[dict[str, Any]] = field(default_factory=list)
    submitted: list[OrderResult] = field(default_factory=list)
    history: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))
    closed: list[dict[str, Any]] = field(default_factory=list)
    status: str = "ACTIVE"
    trading_blocked: bool = False
    name: str = "sim"
    paper: bool = True

    def account(self) -> Account:
        return Account(self.equity, self.last_equity, self.cash, self.status, self.trading_blocked)

    def clock(self) -> Clock:
        now = self.now.tz_convert(MARKET_TZ)
        day = now.normalize()
        open_today = day + pd.Timedelta(hours=9, minutes=30)
        if self.is_open:
            nxt = self._next_weekday(day.date())
        elif now < open_today and now.weekday() < 5:
            nxt = day.date()
        else:
            nxt = self._next_weekday(day.date())
        next_open = pd.Timestamp(nxt).tz_localize(MARKET_TZ) + pd.Timedelta(hours=9, minutes=30)
        close_day = day.date() if self.is_open else nxt
        next_close = pd.Timestamp(close_day).tz_localize(MARKET_TZ) + pd.Timedelta(hours=16)
        return Clock(self.now, self.is_open, next_open, next_close)

    @staticmethod
    def _next_weekday(day: dt.date) -> dt.date:
        nxt = day + dt.timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += dt.timedelta(days=1)
        return nxt

    def previous_trading_day(self, day: dt.date) -> dt.date:
        prev = day - dt.timedelta(days=1)
        while prev.weekday() >= 5:
            prev -= dt.timedelta(days=1)
        return prev

    def position_qty(self, symbol: str) -> float:
        return self.positions.get(symbol, 0.0)

    def open_orders(self, symbol: str) -> list[dict[str, Any]]:
        return [o for o in self.pending if o["symbol"] == symbol]

    def submit_market_order(
        self, symbol: str, qty: int, side: str, time_in_force: str, client_order_id: str
    ) -> OrderResult:
        if any(o.client_order_id == client_order_id for o in self.submitted):
            raise RuntimeError(f"duplicate client_order_id {client_order_id}")
        result = OrderResult(
            id=f"sim-{len(self.submitted) + 1}",
            client_order_id=client_order_id,
            symbol=symbol,
            side=side,
            qty=qty,
            time_in_force=time_in_force,
            status="accepted",
        )
        self.submitted.append(result)
        return result

    def equity_history(self, start: dt.date) -> pd.Series:
        return self.history[self.history.index >= pd.Timestamp(start)]

    def closed_orders(self, symbol: str, start: dt.date) -> list[dict[str, Any]]:
        return list(self.closed)
