"""Acquire economic observations and revision intervals from FRED/ALFRED."""

from __future__ import annotations

import math
import os
from datetime import UTC, date, datetime
from typing import Any, Self

import pandas as pd

from persistra._http import HttpClient
from persistra.errors import AuthenticationError, NoDataError, ResponseError
from persistra.metadata import _attach_metadata

_FIRST_DATE = date(1776, 7, 4)
_LAST_DATE = date(9999, 12, 31)
_PAGE_SIZE = 100000


class Fred:
    """Read native-frequency, untransformed FRED and ALFRED data.

    Supply an API key or set ``PERSISTRA_FRED_API_KEY``. Requests have bounded
    timeouts, retries, and a per-client request rate. Use the client as a context
    manager or call ``close()`` when finished. The client does not retain data.
    Metadata entries preserve ``provider_last_updated`` when supplied. It is a
    series refresh timestamp, not an observation's historical availability.
    """

    def __init__(
        self,
        api_key: str | None = None,
        *,
        timeout: float = 20.0,
        retries: int = 2,
        requests_per_minute: float = 120.0,
    ) -> None:
        key = api_key if api_key is not None else os.environ.get("PERSISTRA_FRED_API_KEY")
        if not isinstance(key, str) or not key.strip():
            raise AuthenticationError("FRED requires an API key or PERSISTRA_FRED_API_KEY.")
        self._http = HttpClient(
            "FRED",
            "https://api.stlouisfed.org/fred",
            key,
            "api_key",
            requests_per_minute=requests_per_minute,
            timeout=timeout,
            retries=retries,
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the client's HTTP session."""
        self._http.close()

    def observations(
        self,
        series_id: str,
        *,
        start: date | str | None = None,
        end: date | str | None = None,
        as_of: date | str | None = None,
    ) -> pd.DataFrame:
        """Return observations known on one calendar date.

        ``start`` and ``end`` bound economic observation dates inclusively.
        ``as_of`` defaults to today's UTC date and is pinned for every request.
        Dates accept Python dates or strict YYYY-MM-DD strings. Rows contain
        ``observation_date``, ``value``, ``realtime_start``, and ``realtime_end``.
        Date columns contain Python dates; ``value`` is float64 with NaN for
        provider missing values. No values are filled, aggregated, or transformed.

        Both real-time columns equal the requested snapshot date. They do not
        establish first publication or intraday availability. Use ``revisions``
        to obtain historical availability intervals. An empty response raises
        ``NoDataError``; malformed responses raise ``ResponseError``.
        """
        snapshot = datetime.now(UTC).date() if as_of is None else _date(as_of, "as_of")
        return self._fetch(series_id, start, end, snapshot, snapshot, "snapshot")

    def revisions(
        self,
        series_id: str,
        *,
        start: date | str | None = None,
        end: date | str | None = None,
    ) -> pd.DataFrame:
        """Return all available historical revision intervals for a series.

        ``start`` and ``end`` bound observation dates inclusively. The complete
        provider real-time domain is requested so bounds do not truncate first
        availability. Columns and missing-value behavior match ``observations``.
        An observation can have several rows, sorted by observation and vintage.

        ``realtime_start`` and ``realtime_end`` are inclusive dates of validity.
        The date 9999-12-31 marks an open-ended provider interval and remains a
        Python date. These dates do not establish exact intraday release times.
        Metadata preserves historical units and other series interpretation by
        real-time interval. Empty responses raise ``NoDataError``.
        """
        return self._fetch(series_id, start, end, _FIRST_DATE, _LAST_DATE, "revisions")

    def _fetch(
        self,
        series_id: str,
        start: date | str | None,
        end: date | str | None,
        realtime_start: date,
        realtime_end: date,
        mode: str,
    ) -> pd.DataFrame:
        if not isinstance(series_id, str) or not series_id.strip():
            raise ValueError("series_id must be a nonempty string.")
        series_id = series_id.strip()
        first = _FIRST_DATE if start is None else _date(start, "start")
        last = _LAST_DATE if end is None else _date(end, "end")
        if first > last:
            raise ValueError("start must not follow end.")
        common: dict[str, str | int] = {
            "series_id": series_id,
            "file_type": "json",
            "realtime_start": realtime_start.isoformat(),
            "realtime_end": realtime_end.isoformat(),
        }
        description, _ = self._http.get("/series", common)
        _check_fields(description, common, ("realtime_start", "realtime_end"))
        series_metadata = _series_metadata(description, series_id, realtime_start, realtime_end)
        params = {
            **common,
            "observation_start": first.isoformat(),
            "observation_end": last.isoformat(),
            "units": "lin",
            "output_type": 1,
            "sort_order": "asc",
            "limit": _PAGE_SIZE,
        }
        records: list[dict[str, Any]] = []
        count: int | None = None
        seen: set[tuple[date, date]] = set()
        while True:
            offset = len(records)
            payload, retrieved_at = self._http.get(
                "/series/observations", {**params, "offset": offset}
            )
            _check_fields(payload, params, tuple(k for k in params if k != "series_id"))
            if payload.get("order_by") != "observation_date":
                raise ResponseError("FRED returned an unexpected observation order.")
            total = payload.get("count")
            returned_offset = payload.get("offset")
            if (
                type(total) is not int
                or total < 0
                or type(returned_offset) is not int
                or returned_offset != offset
                or (count is not None and count != total)
            ):
                raise ResponseError("FRED returned inconsistent observation pagination.")
            count = total
            page = payload.get("observations")
            if not isinstance(page, list):
                raise ResponseError("FRED observations must be a list.")
            if (
                len(page) > _PAGE_SIZE
                or offset + len(page) > count
                or (not page and offset < count)
            ):
                raise ResponseError("FRED returned an incomplete or inconsistent observation page.")
            if count == 0:
                raise NoDataError("FRED returned no observations for the requested dates.")
            for raw in page:
                record = _observation(raw, first, last, realtime_start, realtime_end)
                identity = (record["observation_date"], record["realtime_start"])
                if identity in seen:
                    raise ResponseError("FRED returned duplicate observation intervals.")
                seen.add(identity)
                records.append(record)
            if len(records) == count:
                break
        frame = pd.DataFrame(records).sort_values(
            ["observation_date", "realtime_start"], ignore_index=True
        )
        _check_intervals(frame)
        metadata: dict[str, Any] = {
            "provider": "fred",
            "dataset": "economic_observations",
            "series_id": series_id,
            "retrieved_at": retrieved_at.isoformat(),
            "mode": mode,
            "request": {k: v for k, v in params.items() if k not in ("file_type", "limit")},
            "series_metadata": series_metadata,
            "time_semantics": {
                "observation_date": "economic observation date",
                "realtime_start": "inclusive provider real-time interval start",
                "realtime_end": "inclusive interval end; 9999-12-31 is open-ended",
                "availability": "date-only; snapshot bounds do not establish first availability",
            },
        }
        for field in ("frequency", "units", "seasonal_adjustment"):
            unique = {item[field] for item in series_metadata}
            if len(unique) == 1:
                metadata[field] = unique.pop()
        return _attach_metadata(frame, metadata)


def _date(value: date | str, field: str) -> date:
    if type(value) is date:
        result = value
    elif isinstance(value, str):
        try:
            result = date.fromisoformat(value)
        except ValueError:
            raise ValueError(f"{field} must be a date or YYYY-MM-DD string.") from None
        if result.isoformat() != value:
            raise ValueError(f"{field} must be a date or YYYY-MM-DD string.")
    else:
        raise ValueError(f"{field} must be a date or YYYY-MM-DD string.")
    if result < _FIRST_DATE:
        raise ValueError(f"{field} must be on or after {_FIRST_DATE}.")
    return result


def _response_date(value: Any, field: str) -> date:
    try:
        return _date(value, field)
    except ValueError:
        raise ResponseError(f"FRED returned an invalid {field} date.") from None


def _check_fields(
    payload: dict[str, Any], expected: dict[str, Any], fields: tuple[str, ...]
) -> None:
    for field in fields:
        if payload.get(field) != expected[field] or type(payload.get(field)) is not type(
            expected[field]
        ):
            raise ResponseError(f"FRED returned an unexpected {field}.")


def _series_metadata(
    payload: dict[str, Any], series_id: str, first: date, last: date
) -> list[dict[str, str]]:
    entries = payload.get("seriess")
    if not isinstance(entries, list):
        raise ResponseError("FRED seriess metadata must be a list.")
    if not entries:
        raise NoDataError("FRED returned no series metadata for the requested dates.")
    result = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("id") != series_id:
            raise ResponseError("FRED returned unexpected series metadata identity.")
        start = _response_date(entry.get("realtime_start"), "series realtime_start")
        end = _response_date(entry.get("realtime_end"), "series realtime_end")
        if not first <= start <= end <= last:
            raise ResponseError("FRED returned invalid series real-time bounds.")
        item = {"realtime_start": start.isoformat(), "realtime_end": end.isoformat()}
        for field in ("title", "frequency", "units", "seasonal_adjustment"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ResponseError(f"FRED returned invalid series {field} metadata.")
            item[field] = value
        if "last_updated" in entry:
            updated = entry["last_updated"]
            try:
                if (
                    not isinstance(updated, str)
                    or datetime.fromisoformat(updated).utcoffset() is None
                ):
                    raise ValueError
            except ValueError:
                raise ResponseError(
                    "FRED returned an invalid series last_updated timestamp."
                ) from None
            item["provider_last_updated"] = updated
        result.append(item)
    result.sort(key=lambda item: item["realtime_start"])
    for previous, current in zip(result, result[1:], strict=False):
        if previous["realtime_end"] >= current["realtime_start"]:
            raise ResponseError("FRED returned overlapping series metadata intervals.")
    return result


def _observation(
    raw: Any, first: date, last: date, realtime_start: date, realtime_end: date
) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ResponseError("FRED returned an invalid observation record.")
    observation_date = _response_date(raw.get("date"), "observation")
    start = _response_date(raw.get("realtime_start"), "realtime_start")
    end = _response_date(raw.get("realtime_end"), "realtime_end")
    if not first <= observation_date <= last or not realtime_start <= start <= end <= realtime_end:
        raise ResponseError("FRED returned an observation outside the requested date bounds.")
    raw_value = raw.get("value")
    if raw_value == ".":
        value = float("nan")
    else:
        try:
            if not isinstance(raw_value, str):
                raise ValueError
            value = float(raw_value)
            if not math.isfinite(value):
                raise ValueError
        except ValueError:
            raise ResponseError("FRED returned an invalid observation value.") from None
    return {
        "observation_date": observation_date,
        "value": value,
        "realtime_start": start,
        "realtime_end": end,
    }


def _check_intervals(frame: pd.DataFrame) -> None:
    previous = frame.groupby("observation_date", sort=False)["realtime_end"].shift()
    if (frame["realtime_start"] <= previous).any():
        raise ResponseError("FRED returned overlapping observation intervals.")
