"""Acquire Alpha Vantage prices and corporate actions as pandas tables."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Sequence
from datetime import date, datetime
from types import TracebackType
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from persistra._http import HttpClient
from persistra.errors import AuthenticationError, NoDataError, ResponseError
from persistra.metadata import _attach_metadata

_INTERVALS = {"1min", "5min", "15min", "30min", "60min"}
_OHLC = {
    f"{i}. {name}": f"{name}_raw"
    for i, name in enumerate(("open", "high", "low", "close"), start=1)
}
_UNKNOWN_BOUNDARY = "provider timestamp; interval boundary unspecified"


def _choice(value: str, choices: set[str], name: str) -> str:
    if value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(sorted(choices))}.")
    return value


def _symbol(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or re.search(r"[,\s]", value):
        raise ValueError("A symbol must be a nonblank string without commas or whitespace.")
    return value.upper()


def _required(record: dict[str, Any], key: str) -> Any:
    if key not in record:
        raise ResponseError(f"Alpha Vantage response is missing {key!r}.")
    return record[key]


def _object(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ResponseError(f"Alpha Vantage {name} must be an object.")
    return value


def _number(value: Any, name: str, *, optional: bool = False) -> float:
    if optional and (value is None or value in ("", "None", ".")):
        return math.nan
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ResponseError(f"Alpha Vantage {name} is not numeric.") from None
    if isinstance(value, bool) or not math.isfinite(result):
        raise ResponseError(f"Alpha Vantage {name} must be finite.")
    return result


def _integer(value: Any, name: str) -> int:
    try:
        result = int(value)
        if isinstance(value, bool) or result != _number(value, name):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ResponseError(f"Alpha Vantage {name} must be an integer.") from None
    return result


def _date(value: Any, name: str, *, optional: bool = False) -> date | None:
    if optional and (value is None or value in ("", "None", ".")):
        return None
    try:
        if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ValueError
        return date.fromisoformat(value)
    except ValueError:
        raise ResponseError(f"Alpha Vantage {name} must be a calendar date.") from None


def _timestamp(value: Any) -> datetime:
    try:
        if not isinstance(value, str) or not re.fullmatch(
            r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d{1,6})?", value
        ):
            raise ValueError
        return datetime.fromisoformat(value)
    except ValueError:
        raise ResponseError("Alpha Vantage timestamp must be a local date and time.") from None


def _info(payload: dict[str, Any], name: str) -> str:
    info = _object(_required(payload, "Meta Data"), "Meta Data")
    values = [value for key, value in info.items() if key.endswith(f". {name}")]
    if len(values) != 1 or not isinstance(values[0], str) or not values[0]:
        raise ResponseError(f"Alpha Vantage metadata is missing {name!r}.")
    return values[0]


def _identity(actual: Any, expected: str) -> None:
    if actual != expected:
        raise ResponseError("Alpha Vantage returned a different symbol or currency.")


def _data(payload: dict[str, Any], *, allow_empty: bool = False) -> list[dict[str, Any]]:
    rows = _required(payload, "data")
    if not isinstance(rows, list):
        raise ResponseError("Alpha Vantage data must be a list.")
    if not rows and not allow_empty:
        raise NoDataError("Alpha Vantage returned no observations.")
    return [_object(row, "data row") for row in rows]


def _series(
    payload: dict[str, Any], key: str, fields: dict[str, str], *, intraday: bool = False
) -> pd.DataFrame:
    observations = _object(_required(payload, key), key)
    if not observations:
        raise NoDataError("Alpha Vantage returned no observations.")
    time_column = "timestamp" if intraday else "date"
    rows = []
    for label, values in observations.items():
        values = _object(values, "observation")
        row: dict[str, Any] = {time_column: _timestamp(label) if intraday else _date(label, "date")}
        for source, target in fields.items():
            value = _required(values, source)
            row[target] = (
                _integer(value, source) if target == "volume_raw" else _number(value, source)
            )
        rows.append(row)
    frame = pd.DataFrame(rows).sort_values(time_column, ignore_index=True)
    if intraday:
        try:
            timezone = ZoneInfo(_info(payload, "Time Zone"))
            frame[time_column] = pd.DatetimeIndex(frame[time_column]).tz_localize(timezone)
        except (ValueError, ZoneInfoNotFoundError):
            raise ResponseError(
                "Alpha Vantage timestamps have an invalid timezone or boundary."
            ) from None
    return frame


class AlphaVantage:
    """Fetch equity, index, and FX inputs without managing their storage.

    Pass an API key or set ``PERSISTRA_ALPHAVANTAGE_API_KEY``. Request pacing is
    per client; callers must coordinate clients that share the same key. Use this
    client as a context manager or call ``close`` to release its HTTP session.

    Methods return pandas DataFrames with interpretation metadata in
    ``attrs['persistra']``. Date columns contain Python dates; intraday timestamps
    use the supplied provider timezone. Bulk timestamps remain naive because
    their timezone is not supplied. Retrieval time never implies past availability.
    ``provider_last_refreshed`` preserves the provider's refresh label, not an
    observation's historical availability.
    Empty price responses raise NoDataError. Malformed responses raise
    ResponseError. Request, authentication, entitlement, and rate failures use
    the corresponding errors from ``persistra.errors``.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        timeout: float = 20.0,
        retries: int = 2,
        requests_per_minute: float = 150.0,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("PERSISTRA_ALPHAVANTAGE_API_KEY")
        if not isinstance(key, str) or not key.strip():
            raise AuthenticationError("Set PERSISTRA_ALPHAVANTAGE_API_KEY or pass api_key.")
        self._http = HttpClient(
            "Alpha Vantage",
            "https://www.alphavantage.co",
            key,
            "apikey",
            requests_per_minute=requests_per_minute,
            timeout=timeout,
            retries=retries,
        )

    def __enter__(self) -> AlphaVantage:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying HTTP session."""
        self._http.close()

    def _get(self, function: str, **params: str) -> tuple[dict[str, Any], datetime]:
        return self._http.get("/query", {"function": function, **params})

    @staticmethod
    def _finish(
        frame: pd.DataFrame, dataset: str, retrieved_at: datetime, **metadata: Any
    ) -> pd.DataFrame:
        return _attach_metadata(
            frame,
            {
                "provider": "alpha_vantage",
                "dataset": dataset,
                "retrieved_at": retrieved_at.isoformat(),
                **metadata,
            },
        )

    def daily(self, symbol: str, *, outputsize: str = "full") -> pd.DataFrame:
        """Return dated raw OHLCV and a separate provider-adjusted close.

        ``outputsize`` is ``full`` or ``compact`` (latest 100 bars). Raw prices
        use ``open_raw``, ``high_raw``, ``low_raw``, and ``close_raw``;
        ``volume_raw`` retains share units. ``provider_adjusted_close`` includes
        the provider's current split/dividend adjustments, without a historical
        availability guarantee. Corporate actions come from separate methods.
        """
        symbol = _symbol(symbol)
        _choice(outputsize, {"compact", "full"}, "outputsize")
        payload, retrieved = self._get(
            "TIME_SERIES_DAILY_ADJUSTED", symbol=symbol, outputsize=outputsize
        )
        _identity(_info(payload, "Symbol"), symbol)
        frame = _series(
            payload,
            "Time Series (Daily)",
            {
                **_OHLC,
                "5. adjusted close": "provider_adjusted_close",
                "6. volume": "volume_raw",
            },
        )
        return self._finish(
            frame,
            "equity_daily",
            retrieved,
            symbol=symbol,
            frequency="daily",
            timezone=_info(payload, "Time Zone"),
            provider_last_refreshed=_info(payload, "Last Refreshed"),
            session="provider daily session",
            bar_label="provider session date",
            currency=None,
            adjustment={"*_raw": "as traded", "provider_adjusted_close": "provider split/dividend"},
            units={"*_raw": "price in unspecified currency", "volume_raw": "shares"},
        )

    def intraday(
        self,
        symbol: str,
        *,
        interval: str = "1min",
        month: str | None = None,
        outputsize: str = "compact",
        extended_hours: bool = False,
        entitlement: str = "realtime",
    ) -> pd.DataFrame:
        """Return raw intraday OHLCV with provider-local, aware timestamps.

        Intervals are 1, 5, 15, 30, or 60 minutes, written as ``'1min'`` etc.
        ``month='YYYY-MM'`` selects historical data. Full output covers that month
        or the trailing 30 days; compact output contains up to 100 bars. Regular
        hours are requested by default. Entitlement is ``realtime``, ``delayed``,
        or ``historical``. The provider does not specify the bar's timestamp
        boundary or guarantee its completion; callers must resolve availability.
        """
        symbol = _symbol(symbol)
        _choice(interval, _INTERVALS, "interval")
        _choice(outputsize, {"compact", "full"}, "outputsize")
        _choice(entitlement, {"realtime", "delayed", "historical"}, "entitlement")
        if not isinstance(extended_hours, bool):
            raise ValueError("extended_hours must be a boolean.")
        params = {
            "symbol": symbol,
            "interval": interval,
            "outputsize": outputsize,
            "adjusted": "false",
            "extended_hours": str(extended_hours).lower(),
        }
        if entitlement != "historical":
            params["entitlement"] = entitlement
        if month is not None:
            if not isinstance(month, str) or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month):
                raise ValueError("month must use YYYY-MM.")
            params["month"] = month
        payload, retrieved = self._get("TIME_SERIES_INTRADAY", **params)
        _identity(_info(payload, "Symbol"), symbol)
        _identity(_info(payload, "Interval"), interval)
        frame = _series(
            payload,
            f"Time Series ({interval})",
            {**_OHLC, "5. volume": "volume_raw"},
            intraday=True,
        )
        return self._finish(
            frame,
            "equity_intraday",
            retrieved,
            symbol=symbol,
            frequency=interval,
            timezone=_info(payload, "Time Zone"),
            provider_last_refreshed=_info(payload, "Last Refreshed"),
            session="regular and extended" if extended_hours else "regular",
            bar_label=_UNKNOWN_BOUNDARY,
            adjustment="as traded",
            currency=None,
            units={"prices": "unspecified currency", "volume_raw": "shares"},
            entitlement=entitlement,
        )

    def quotes(self, symbols: Sequence[str]) -> pd.DataFrame:
        """Return one bulk snapshot for 1–100 distinct US symbols.

        OHLCV columns retain provider names and describe the provider's daily
        snapshot, not minute bars. Extended-hours fields stay separate. Percent
        changes use percentage points. ``provider_timestamp`` has no supplied
        timezone or exact event definition. Missing symbols produce absent rows;
        metadata retains the requested symbols. No historic availability is implied.
        """
        return self._bulk(symbols, bid_ask=False)

    def bid_ask(self, symbols: Sequence[str]) -> pd.DataFrame:
        """Return one bid/ask snapshot for 1–100 distinct US symbols.

        Keep zero prices and sizes, including closed-market snapshots. Size units
        and the naive ``provider_timestamp`` timezone are unspecified. These
        observations do not establish executable prices or share quantities.
        Missing symbols remain absent and requested symbols remain in metadata.
        """
        return self._bulk(symbols, bid_ask=True)

    def _bulk(self, symbols: Sequence[str], *, bid_ask: bool) -> pd.DataFrame:
        if isinstance(symbols, str):
            raise ValueError("symbols must be a sequence of separate symbol strings.")
        requested = [_symbol(symbol) for symbol in symbols]
        if not 1 <= len(requested) <= 100 or len(set(requested)) != len(requested):
            raise ValueError("Request between 1 and 100 distinct symbols.")
        function = "REALTIME_BULK_BID_ASK_PRICES" if bid_ask else "REALTIME_BULK_QUOTES"
        payload, retrieved = self._get(function, symbol=",".join(requested))
        numbers = (
            ("bid_price", "ask_price")
            if bid_ask
            else (
                "open",
                "high",
                "low",
                "close",
                "previous_close",
                "change",
                "change_percent",
            )
        )
        integers = ("bid_size", "ask_size") if bid_ask else ("volume",)
        optional = (
            ()
            if bid_ask
            else (
                "extended_hours_quote",
                "extended_hours_change",
                "extended_hours_change_percent",
            )
        )
        rows = []
        seen = set()
        for record in _data(payload):
            symbol = _required(record, "symbol")
            if not isinstance(symbol, str) or symbol not in requested or symbol in seen:
                raise ResponseError("Alpha Vantage returned an unexpected or duplicate symbol.")
            seen.add(symbol)
            row = {
                "symbol": symbol,
                "provider_timestamp": _timestamp(_required(record, "timestamp")),
            }
            row.update({field: _number(_required(record, field), field) for field in numbers})
            row.update({field: _integer(_required(record, field), field) for field in integers})
            row.update(
                {field: _number(record.get(field), field, optional=True) for field in optional}
            )
            rows.append(row)
        return self._finish(
            pd.DataFrame(rows),
            "equity_bid_ask" if bid_ask else "equity_quotes",
            retrieved,
            requested_symbols=requested,
            frequency="snapshot",
            timezone=None,
            session="regular and extended",
            bar_label=None,
            currency=None,
            adjustment="provider snapshot; adjustment convention unspecified",
            timestamp_meaning="provider timestamp; timezone and event definition unspecified",
            units={"prices": "unspecified currency", "sizes": "unspecified"}
            if bid_ask
            else {
                "prices": "unspecified currency",
                "volume": "provider daily volume",
                "change_percent": "percentage points",
                "extended_hours_change_percent": "percentage points",
            },
        )

    def splits(self, symbol: str) -> pd.DataFrame:
        """Return effective dates and split factors (new shares per old share).

        The endpoint supplies no announcement or historical availability date.
        An empty action list returns an empty table. This method does not adjust
        prices or treat retrieval time as the event's historical availability.
        """
        symbol = _symbol(symbol)
        payload, retrieved = self._get("SPLITS", symbol=symbol)
        _identity(_required(payload, "symbol"), symbol)
        rows = []
        for record in _data(payload, allow_empty=True):
            factor = _number(_required(record, "split_factor"), "split_factor")
            if factor <= 0:
                raise ResponseError("Alpha Vantage split_factor must be positive.")
            rows.append(
                {
                    "effective_date": _date(_required(record, "effective_date"), "effective_date"),
                    "split_factor": factor,
                }
            )
        frame = pd.DataFrame(rows, columns=["effective_date", "split_factor"])
        frame["split_factor"] = frame["split_factor"].astype("float64")
        frame = frame.sort_values("effective_date", ignore_index=True)
        if frame["effective_date"].duplicated().any():
            raise ResponseError("Alpha Vantage returned duplicate split effective dates.")
        return self._finish(
            frame,
            "equity_splits",
            retrieved,
            symbol=symbol,
            frequency="event",
            timezone=None,
            session=None,
            bar_label="effective calendar date",
            adjustment=None,
            units={"split_factor": "new shares per old share"},
            availability=None,
        )

    def dividends(self, symbol: str) -> pd.DataFrame:
        """Return ex, declaration, record, and payment dates plus dividend amounts.

        Preserve missing optional dates as None. Empty action lists return empty
        tables. Currency and ordinary/special classification are not supplied;
        callers must establish both before assuming ordinary cash dividends.
        Declaration dates have calendar precision, not exact publication times.
        Amounts remain provider values; the endpoint does not specify adjustment.
        """
        symbol = _symbol(symbol)
        payload, retrieved = self._get("DIVIDENDS", symbol=symbol)
        _identity(_required(payload, "symbol"), symbol)
        optional = ("declaration_date", "record_date", "payment_date")
        rows = []
        for record in _data(payload, allow_empty=True):
            row: dict[str, Any] = {
                "ex_dividend_date": _date(_required(record, "ex_dividend_date"), "ex_dividend_date")
            }
            row.update(
                {field: _date(record.get(field), field, optional=True) for field in optional}
            )
            row["amount"] = _number(_required(record, "amount"), "amount")
            rows.append(row)
        frame = pd.DataFrame(rows, columns=["ex_dividend_date", *optional, "amount"])
        frame["amount"] = frame["amount"].astype("float64")
        frame = frame.sort_values("ex_dividend_date", ignore_index=True)
        return self._finish(
            frame,
            "equity_dividends",
            retrieved,
            symbol=symbol,
            frequency="event",
            timezone=None,
            session=None,
            bar_label="provider calendar dates",
            currency=None,
            adjustment="unspecified",
            dividend_type=None,
            units={"amount": "provider dividend amount; currency unspecified"},
        )

    def index(self, symbol: str, *, interval: str = "daily") -> pd.DataFrame:
        """Return OHLC index levels for SPX, NDX, COMP, VIX, or RUT.

        ``interval`` is daily, weekly, or monthly. Columns are ``date``, ``open``,
        ``high``, ``low``, and ``close``. Dates are provider period labels; their
        exact boundary and availability are unspecified. Levels are index points,
        not tradable equity prices or dividend-inclusive portfolio returns.
        """
        symbol = _choice(_symbol(symbol), {"SPX", "NDX", "COMP", "VIX", "RUT"}, "symbol")
        _choice(interval, {"daily", "weekly", "monthly"}, "interval")
        payload, retrieved = self._get("INDEX_DATA", symbol=symbol, interval=interval)
        _identity(_required(payload, "symbol"), symbol)
        _identity(_required(payload, "interval"), interval)
        rows = []
        for record in _data(payload):
            rows.append(
                {
                    "date": _date(_required(record, "date"), "date"),
                    **{
                        field: _number(_required(record, field), field)
                        for field in ("open", "high", "low", "close")
                    },
                }
            )
        frame = pd.DataFrame(rows).sort_values("date", ignore_index=True)
        if frame["date"].duplicated().any():
            raise ResponseError("Alpha Vantage returned duplicate index dates.")
        return self._finish(
            frame,
            "index",
            retrieved,
            symbol=symbol,
            name=payload.get("name"),
            frequency=interval,
            timezone=None,
            session=None,
            bar_label="provider period date; boundary unspecified",
            currency=None,
            units="index_points",
            adjustment="provider index methodology",
        )

    def fx_daily(
        self, from_symbol: str, to_symbol: str, *, outputsize: str = "full"
    ) -> pd.DataFrame:
        """Return daily OHLC rates in quote-currency units per base-currency unit.

        Supply three-letter fiat currency codes. Columns are ``date`` and
        ``open_raw`` through ``close_raw``; no volume is supplied. Output size is
        full or compact (100 rows). The latest daily bar may still be developing.
        """
        return self._fx(from_symbol, to_symbol, outputsize=outputsize, interval=None)

    def fx_intraday(
        self,
        from_symbol: str,
        to_symbol: str,
        *,
        interval: str = "5min",
        outputsize: str = "compact",
    ) -> pd.DataFrame:
        """Return intraday FX OHLC rates with provider-timezone timestamps.

        Use three-letter fiat codes and 1min, 5min, 15min, 30min, or 60min bars.
        Rates use quote-currency units per base-currency unit. Volume, exact bar
        boundaries, and exact availability are not supplied. Compact requests up
        to 100 observations; full requests all available intraday observations.
        """
        _choice(interval, _INTERVALS, "interval")
        return self._fx(from_symbol, to_symbol, outputsize=outputsize, interval=interval)

    def _fx(
        self, from_symbol: str, to_symbol: str, *, outputsize: str, interval: str | None
    ) -> pd.DataFrame:
        base, quote = _symbol(from_symbol), _symbol(to_symbol)
        if (
            not re.fullmatch("[A-Z]{3}", base)
            or not re.fullmatch("[A-Z]{3}", quote)
            or base == quote
        ):
            raise ValueError("Supply two distinct three-letter fiat currency codes.")
        _choice(outputsize, {"compact", "full"}, "outputsize")
        params = {"from_symbol": base, "to_symbol": quote, "outputsize": outputsize}
        if interval is not None:
            params["interval"] = interval
        payload, retrieved = self._get("FX_INTRADAY" if interval else "FX_DAILY", **params)
        _identity(_info(payload, "From Symbol"), base)
        _identity(_info(payload, "To Symbol"), quote)
        if interval:
            _identity(_info(payload, "Interval"), interval)
        frame = _series(
            payload, f"Time Series FX ({interval or 'Daily'})", _OHLC, intraday=interval is not None
        )
        return self._finish(
            frame,
            "fx_intraday" if interval else "fx_daily",
            retrieved,
            base_currency=base,
            quote_currency=quote,
            frequency=interval or "daily",
            timezone=_info(payload, "Time Zone"),
            provider_last_refreshed=_info(payload, "Last Refreshed"),
            session="provider FX session",
            bar_label=_UNKNOWN_BOUNDARY
            if interval
            else "provider date; daily boundary unspecified",
            adjustment="provider unadjusted FX rates",
            units=f"{quote} per {base}",
            currency=quote,
        )
