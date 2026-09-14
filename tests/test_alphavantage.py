"""Test Alpha Vantage normalization with small invented responses."""

from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
import pytest

from persistra._http import HttpClient
from persistra.alphavantage import AlphaVantage
from persistra.errors import AuthenticationError, NoDataError, ResponseError

_RETRIEVED = datetime(2026, 1, 9, 18, tzinfo=UTC)


def _reply(monkeypatch: pytest.MonkeyPatch, payload: dict[str, Any]) -> list[dict[str, Any]]:
    calls = []

    def get(self: HttpClient, path: str, params: dict[str, Any]):
        assert path == "/query"
        calls.append(params)
        return payload, _RETRIEVED

    monkeypatch.setattr(HttpClient, "get", get)
    return calls


def _ohlc() -> dict[str, str]:
    return {"1. open": "10", "2. high": "12", "3. low": "9", "4. close": "11"}


def _daily() -> dict[str, Any]:
    return {
        "Meta Data": {
            "2. Symbol": "TEST",
            "3. Last Refreshed": "2026-01-08",
            "5. Time Zone": "US/Eastern",
        },
        "Time Series (Daily)": {
            "2026-01-08": {
                **_ohlc(),
                "5. adjusted close": "5.5",
                "6. volume": "100",
                "7. dividend amount": "1",
                "8. split coefficient": "2",
            },
            "2026-01-06": {**_ohlc(), "5. adjusted close": "5.0", "6. volume": "90"},
        },
    }


def test_daily_keeps_raw_prices_dates_and_gaps(monkeypatch):
    calls = _reply(monkeypatch, _daily())
    with AlphaVantage("test") as client:
        frame = client.daily("test")
    assert calls == [
        {"function": "TIME_SERIES_DAILY_ADJUSTED", "symbol": "TEST", "outputsize": "full"}
    ]
    assert frame["date"].tolist() == [date(2026, 1, 6), date(2026, 1, 8)]
    assert frame["close_raw"].tolist() == [11, 11]
    assert frame["provider_adjusted_close"].tolist() == [5, 5.5]
    assert frame["volume_raw"].tolist() == [90, 100]
    assert "split_coefficient" not in frame and "dividend_amount" not in frame
    metadata = frame.attrs["persistra"]
    assert metadata["currency"] is None
    assert metadata["retrieved_at"] == _RETRIEVED.isoformat()
    assert metadata["provider_last_refreshed"] == "2026-01-08"
    assert "available_at" not in frame


def test_intraday_requests_raw_regular_bars_and_preserves_dst(monkeypatch):
    payload = {
        "Meta Data": {
            "2. Symbol": "TEST",
            "3. Last Refreshed": "2025-03-10 09:30:00",
            "4. Interval": "1min",
            "6. Time Zone": "US/Eastern",
        },
        "Time Series (1min)": {
            "2025-03-10 09:30:00": {**_ohlc(), "5. volume": "10"},
            "2025-03-07 09:30:00": {**_ohlc(), "5. volume": "20"},
        },
    }
    calls = _reply(monkeypatch, payload)
    with AlphaVantage("test") as client:
        frame = client.intraday("TEST", month="2025-03", entitlement="historical")
    assert calls[0]["adjusted"] == "false"
    assert calls[0]["extended_hours"] == "false"
    assert calls[0]["month"] == "2025-03"
    assert "entitlement" not in calls[0]
    assert frame["timestamp"].iloc[0].utcoffset() == timedelta(hours=-5)
    assert frame["timestamp"].iloc[1].utcoffset() == timedelta(hours=-4)
    assert "boundary unspecified" in frame.attrs["persistra"]["bar_label"]
    assert frame.attrs["persistra"]["provider_last_refreshed"] == "2025-03-10 09:30:00"
    assert "available_at" not in frame


def test_bulk_quotes_preserve_missing_symbols_and_unknown_timestamp_zone(monkeypatch):
    calls = _reply(
        monkeypatch,
        {
            "data": [
                {
                    "symbol": "ONE",
                    "timestamp": "2026-01-08 16:00:00.125",
                    "open": "10",
                    "high": "12",
                    "low": "9",
                    "close": "11",
                    "volume": "100",
                    "previous_close": "10",
                    "change": "1",
                    "change_percent": "10",
                }
            ]
        },
    )
    with AlphaVantage("test") as client:
        frame = client.quotes(["ONE", "TWO"])
    assert calls[0]["symbol"] == "ONE,TWO"
    assert frame["symbol"].tolist() == ["ONE"]
    assert frame["provider_timestamp"].iloc[0].tzinfo is None
    assert frame["provider_timestamp"].iloc[0].microsecond == 125000
    assert frame["change_percent"].iloc[0] == 10
    assert pd.isna(frame["extended_hours_quote"].iloc[0])
    assert frame.attrs["persistra"]["requested_symbols"] == ["ONE", "TWO"]
    assert frame.attrs["persistra"]["timezone"] is None


def test_bid_ask_preserves_closed_market_zero_values(monkeypatch):
    _reply(
        monkeypatch,
        {
            "data": [
                {
                    "symbol": "TEST",
                    "timestamp": "2026-01-08 20:00:00",
                    "bid_price": "0.0",
                    "bid_size": "0",
                    "ask_price": "0.0",
                    "ask_size": "0",
                }
            ]
        },
    )
    with AlphaVantage("test") as client:
        frame = client.bid_ask(["TEST"])
    assert frame[["bid_price", "ask_price", "bid_size", "ask_size"]].iloc[0].tolist() == [0] * 4
    assert frame.attrs["persistra"]["units"]["sizes"] == "unspecified"


def test_dividends_keep_calendar_dates_and_missing_optional_dates(monkeypatch):
    _reply(
        monkeypatch,
        {
            "symbol": "TEST",
            "data": [
                {
                    "ex_dividend_date": "2026-01-08",
                    "declaration_date": "None",
                    "record_date": "",
                    "payment_date": "2026-01-30",
                    "amount": "0.25",
                }
            ],
        },
    )
    with AlphaVantage("test") as client:
        frame = client.dividends("TEST")
    assert frame.iloc[0].to_dict() == {
        "ex_dividend_date": date(2026, 1, 8),
        "declaration_date": None,
        "record_date": None,
        "payment_date": date(2026, 1, 30),
        "amount": 0.25,
    }
    assert frame.attrs["persistra"]["dividend_type"] is None
    assert frame.attrs["persistra"]["currency"] is None


def test_splits_keep_factors_separate_without_inventing_availability(monkeypatch):
    _reply(
        monkeypatch,
        {
            "symbol": "TEST",
            "data": [
                {"effective_date": "2026-01-08", "split_factor": "0.5"},
                {"effective_date": "2024-02-01", "split_factor": "4"},
            ],
        },
    )
    with AlphaVantage("test") as client:
        frame = client.splits("TEST")
    assert frame["split_factor"].tolist() == [4, 0.5]
    assert frame["effective_date"].tolist() == [date(2024, 2, 1), date(2026, 1, 8)]
    assert frame.attrs["persistra"]["availability"] is None
    assert "available_at" not in frame


@pytest.mark.parametrize("method", ["dividends", "splits"])
def test_empty_action_list_is_valid(monkeypatch, method):
    _reply(monkeypatch, {"symbol": "TEST", "data": []})
    with AlphaVantage("test") as client:
        assert getattr(client, method)("TEST").empty


def test_duplicate_split_dates_fail_before_events_can_be_applied_twice(monkeypatch):
    _reply(
        monkeypatch,
        {
            "symbol": "TEST",
            "data": [
                {"effective_date": "2026-01-08", "split_factor": "2"},
                {"effective_date": "2026-01-08", "split_factor": "2"},
            ],
        },
    )
    with AlphaVantage("test") as client, pytest.raises(ResponseError, match="duplicate split"):
        client.splits("TEST")


def test_index_uses_points_without_volume(monkeypatch):
    _reply(
        monkeypatch,
        {
            "symbol": "SPX",
            "name": "Test index",
            "interval": "daily",
            "data": [
                {"date": "2026-01-08", "open": "100", "high": "102", "low": "99", "close": "101"},
            ],
        },
    )
    with AlphaVantage("test") as client:
        frame = client.index("SPX")
    assert frame["close"].tolist() == [101]
    assert "volume" not in frame
    assert frame.attrs["persistra"]["units"] == "index_points"


@pytest.mark.parametrize("intraday", [False, True])
def test_fx_preserves_rate_direction_and_never_invents_volume(monkeypatch, intraday):
    period = "5min" if intraday else "Daily"
    label = "2026-01-08 12:00:00" if intraday else "2026-01-08"
    calls = _reply(
        monkeypatch,
        {
            "Meta Data": {
                "2. From Symbol": "EUR",
                "3. To Symbol": "USD",
                "4. Last Refreshed": label,
                "5. Interval": "5min",
                "7. Time Zone": "UTC",
            },
            f"Time Series FX ({period})": {label: _ohlc()},
        },
    )
    with AlphaVantage("test") as client:
        frame = client.fx_intraday("EUR", "USD") if intraday else client.fx_daily("EUR", "USD")
    assert frame["close_raw"].tolist() == [11]
    assert "volume_raw" not in frame
    assert frame.attrs["persistra"]["units"] == "USD per EUR"
    assert calls[0]["from_symbol"] == "EUR"
    assert frame.attrs["persistra"]["quote_currency"] == "USD"
    assert frame.attrs["persistra"]["provider_last_refreshed"] == label


@pytest.mark.parametrize("defect", ["missing", "number", "date", "symbol", "timezone"])
def test_malformed_daily_observations_fail(monkeypatch, defect):
    payload = _daily()
    row = payload["Time Series (Daily)"]["2026-01-08"]
    if defect == "missing":
        del row["4. close"]
    elif defect == "number":
        row["4. close"] = "NaN"
    elif defect == "date":
        payload["Time Series (Daily)"]["2026-02-30"] = row
    elif defect == "symbol":
        payload["Meta Data"]["2. Symbol"] = "WRONG"
    else:
        del payload["Meta Data"]["5. Time Zone"]
    _reply(monkeypatch, payload)
    with AlphaVantage("test") as client, pytest.raises(ResponseError):
        client.daily("TEST")


def test_empty_bars_differ_from_malformed_payload(monkeypatch):
    payload = _daily()
    payload["Time Series (Daily)"] = {}
    _reply(monkeypatch, payload)
    with AlphaVantage("test") as client, pytest.raises(NoDataError):
        client.daily("TEST")
    del payload["Time Series (Daily)"]
    with AlphaVantage("test") as client, pytest.raises(ResponseError):
        client.daily("TEST")


@pytest.mark.parametrize(
    "symbols", [[], ["TEST", "test"], [" "], ["A,B"], [str(i) for i in range(101)]]
)
def test_invalid_bulk_requests_fail_before_http(monkeypatch, symbols):
    calls = _reply(monkeypatch, {})
    with AlphaVantage("test") as client, pytest.raises(ValueError):
        client.quotes(symbols)
    assert not calls


def test_credentials_are_explicit_or_read_from_environment(monkeypatch):
    monkeypatch.delenv("PERSISTRA_ALPHAVANTAGE_API_KEY", raising=False)
    with pytest.raises(AuthenticationError):
        AlphaVantage()
    monkeypatch.setenv("PERSISTRA_ALPHAVANTAGE_API_KEY", "test")
    with AlphaVantage():
        pass
