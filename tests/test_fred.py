"""Use tiny synthetic responses to check FRED acquisition semantics."""

from copy import deepcopy
from datetime import UTC, date, datetime
from typing import Any

import pandas as pd
import pytest

import persistra.fred as fred_module
from persistra._http import HttpClient
from persistra.errors import AuthenticationError, NoDataError, ResponseError
from persistra.fred import Fred

_RETRIEVED = datetime(2026, 9, 12, 15, tzinfo=UTC)
_AS_OF = "2026-09-12"
_FIRST = "1776-07-04"
_LAST = "9999-12-31"


def _description(first: str = _AS_OF, last: str = _AS_OF) -> dict[str, Any]:
    return {
        "realtime_start": first,
        "realtime_end": last,
        "seriess": [
            {
                "id": "TEST",
                "realtime_start": first,
                "realtime_end": last,
                "title": "Synthetic measure",
                "frequency": "Monthly",
                "units": "Index",
                "seasonal_adjustment": "Not Seasonally Adjusted",
                "last_updated": "2026-09-11 07:00:00-05",
            }
        ],
    }


def _row(
    day: str = "2020-01-01", value: str = "10.0", first: str = _AS_OF, last: str = _AS_OF
) -> dict[str, Any]:
    return {"date": day, "value": value, "realtime_start": first, "realtime_end": last}


def _page(
    rows: list[dict[str, Any]],
    *,
    first: str = _AS_OF,
    last: str = _AS_OF,
    count: int | None = None,
    offset: int = 0,
) -> dict[str, Any]:
    return {
        "realtime_start": first,
        "realtime_end": last,
        "observation_start": "2020-01-01",
        "observation_end": "2020-12-31",
        "units": "lin",
        "output_type": 1,
        "file_type": "json",
        "order_by": "observation_date",
        "sort_order": "asc",
        "count": len(rows) if count is None else count,
        "offset": offset,
        "limit": fred_module._PAGE_SIZE,
        "observations": rows,
    }


def _responses(
    monkeypatch: pytest.MonkeyPatch, payloads: list[dict[str, Any]]
) -> list[tuple[str, dict[str, str | int]]]:
    queue = iter(payloads)
    calls = []

    def get(self: HttpClient, path: str, params: dict[str, str | int]):
        calls.append((path, params.copy()))
        return deepcopy(next(queue)), _RETRIEVED

    monkeypatch.setattr(HttpClient, "get", get)
    return calls


def _snapshot(client: Fred, **kwargs: Any) -> pd.DataFrame:
    return client.observations("TEST", start="2020-01-01", end="2020-12-31", **kwargs)


def test_snapshot_pins_as_of_and_preserves_missing_observations(monkeypatch):
    calls = _responses(monkeypatch, [_description(), _page([_row(), _row("2020-02-01", ".")])])
    with Fred("test-key") as client:
        result = _snapshot(client, as_of=date(2026, 9, 12))

    assert result["observation_date"].tolist() == [date(2020, 1, 1), date(2020, 2, 1)]
    assert result["value"].iloc[0] == 10.0
    assert pd.isna(result["value"].iloc[1])
    assert str(result["value"].dtype) == "float64"
    assert result["realtime_start"].tolist() == [date(2026, 9, 12)] * 2
    assert result["realtime_end"].equals(result["realtime_start"])
    assert len(calls) == 2
    for _, params in calls:
        assert params["realtime_start"] == params["realtime_end"] == _AS_OF
    assert calls[1][1]["units"] == "lin"
    assert "frequency" not in calls[1][1]
    metadata = result.attrs["persistra"]
    assert metadata["mode"] == "snapshot"
    assert metadata["units"] == "Index"
    assert metadata["retrieved_at"] == _RETRIEVED.isoformat()
    assert metadata["request"]["observation_start"] == "2020-01-01"
    assert metadata["series_metadata"][0]["provider_last_updated"] == "2026-09-11 07:00:00-05"


def test_default_snapshot_date_uses_utc_and_pins_all_requests(monkeypatch):
    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz is UTC
            return cls(2026, 9, 12, 0, 1, tzinfo=UTC)

    monkeypatch.setattr(fred_module, "datetime", FixedDatetime)
    calls = _responses(monkeypatch, [_description(), _page([_row()])])
    with Fred("test-key") as client:
        _snapshot(client)
    assert all(params["realtime_start"] == _AS_OF for _, params in calls)


def test_revisions_paginate_and_preserve_historical_units_and_open_end(monkeypatch):
    monkeypatch.setattr(fred_module, "_PAGE_SIZE", 2)
    description = _description(_FIRST, _LAST)
    earlier = description["seriess"][0]
    earlier["realtime_end"] = "2021-12-31"
    later = {**earlier, "realtime_start": "2022-01-01", "realtime_end": _LAST, "units": "New index"}
    description["seriess"].append(later)
    rows = [
        _row(first="2020-02-03", last="2020-03-02"),
        _row(value="11.0", first="2020-03-03", last=_LAST),
        _row("2020-02-01", ".", first="2020-03-03", last=_LAST),
    ]
    calls = _responses(
        monkeypatch,
        [
            description,
            _page(rows[:2], first=_FIRST, last=_LAST, count=3),
            _page(rows[2:], first=_FIRST, last=_LAST, count=3, offset=2),
        ],
    )
    with Fred("test-key") as client:
        result = client.revisions("TEST", start="2020-01-01", end="2020-12-31")
    assert len(result) == 3
    assert result["realtime_start"].iloc[0] == date(2020, 2, 3)
    assert result["realtime_end"].iloc[1] == date(9999, 12, 31)
    assert pd.isna(result["value"].iloc[2])
    assert calls[1][1]["offset"] == 0
    assert calls[2][1]["offset"] == 2
    metadata = result.attrs["persistra"]
    assert metadata["mode"] == "revisions"
    assert "units" not in metadata
    assert [item["units"] for item in metadata["series_metadata"]] == ["Index", "New index"]
    assert metadata["frequency"] == "Monthly"


@pytest.mark.parametrize("value", ["20200101", "2020-1-1", "2020-02-30", datetime(2020, 1, 1), 5])
def test_invalid_input_dates_fail_before_requests(monkeypatch, value):
    calls = _responses(monkeypatch, [])
    with Fred("test-key") as client, pytest.raises(ValueError, match="date|YYYY"):
        client.observations("TEST", start=value)
    assert not calls


def test_reversed_observation_bounds_fail_before_requests(monkeypatch):
    calls = _responses(monkeypatch, [])
    with Fred("test-key") as client, pytest.raises(ValueError, match="start must not follow end"):
        client.revisions("TEST", start="2020-03-01", end="2020-01-01")
    assert not calls


@pytest.mark.parametrize(
    ("field", "value"),
    [("count", "1"), ("offset", 1), ("units", "chg"), ("realtime_start", "2020-01-01")],
)
def test_inconsistent_response_envelope_is_rejected(monkeypatch, field, value):
    payload = _page([_row()])
    payload[field] = value
    _responses(monkeypatch, [_description(), payload])
    with Fred("test-key") as client, pytest.raises(ResponseError):
        _snapshot(client, as_of=_AS_OF)


@pytest.mark.parametrize("failure", ["empty", "duplicate", "count_changed"])
def test_broken_pagination_cannot_return_partial_or_duplicate_data(monkeypatch, failure):
    monkeypatch.setattr(fred_module, "_PAGE_SIZE", 1)
    next_rows = [] if failure == "empty" else [_row()]
    second = _page(next_rows, count=3 if failure == "count_changed" else 2, offset=1)
    _responses(monkeypatch, [_description(), _page([_row()], count=2), second])
    with Fred("test-key") as client, pytest.raises(ResponseError):
        _snapshot(client, as_of=_AS_OF)


@pytest.mark.parametrize("value", ["not a number", "NaN", "inf", None])
def test_invalid_numeric_values_are_not_silently_made_missing(monkeypatch, value):
    row = _row()
    row["value"] = value
    _responses(monkeypatch, [_description(), _page([row])])
    with Fred("test-key") as client, pytest.raises(ResponseError, match="observation value"):
        _snapshot(client, as_of=_AS_OF)


def test_overlapping_revision_intervals_are_rejected(monkeypatch):
    rows = [
        _row(first="2020-02-01", last="2020-03-01"),
        _row(value="11", first="2020-03-01", last=_LAST),
    ]
    _responses(monkeypatch, [_description(_FIRST, _LAST), _page(rows, first=_FIRST, last=_LAST)])
    with Fred("test-key") as client, pytest.raises(ResponseError, match="overlapping"):
        client.revisions("TEST", start="2020-01-01", end="2020-12-31")


@pytest.mark.parametrize(
    ("field", "value"),
    [("date", "2020-13-01"), ("date", "2019-12-01"), ("realtime_start", "2026-09-11")],
)
def test_invalid_or_out_of_bounds_dates_are_rejected(monkeypatch, field, value):
    row = _row()
    row[field] = value
    _responses(monkeypatch, [_description(), _page([row])])
    with Fred("test-key") as client, pytest.raises(ResponseError, match="date|bounds"):
        _snapshot(client, as_of=_AS_OF)


@pytest.mark.parametrize(
    ("field", "value"),
    [("id", "OTHER"), ("units", ""), ("realtime_end", "2026-09-10")],
)
def test_invalid_interpretation_metadata_is_rejected(monkeypatch, field, value):
    description = _description()
    description["seriess"][0][field] = value
    _responses(monkeypatch, [description])
    with Fred("test-key") as client, pytest.raises(ResponseError):
        _snapshot(client, as_of=_AS_OF)


def test_empty_response_differs_from_all_missing_observations(monkeypatch):
    _responses(monkeypatch, [_description(), _page([])])
    with Fred("test-key") as client, pytest.raises(NoDataError):
        _snapshot(client, as_of=_AS_OF)

    _responses(monkeypatch, [_description(), _page([_row(value=".")])])
    with Fred("test-key") as client:
        result = _snapshot(client, as_of=_AS_OF)
    assert len(result) == 1
    assert bool(result["value"].isna().all())


def test_missing_credentials_and_environment_key(monkeypatch):
    monkeypatch.delenv("PERSISTRA_FRED_API_KEY", raising=False)
    with pytest.raises(AuthenticationError):
        Fred()
    monkeypatch.setenv("PERSISTRA_FRED_API_KEY", "test-env-key")
    with Fred() as client:
        assert client is not None
    with pytest.raises(AuthenticationError):
        Fred("")
