"""Select historical economic observations under a date-only availability policy."""

from datetime import date, datetime, time, timedelta
from typing import Any, cast

import exchange_calendars as xcals
import pandas as pd
from exchange_calendars.errors import CalendarError

from persistra.calendars import next_session_open
from persistra.metadata import _derived_metadata, metadata


def select_vintages(
    revisions: pd.DataFrame,
    decision_time: datetime | str,
    *,
    calendar: str = "XNYS",
    publication_lag: timedelta | str,
) -> pd.DataFrame:
    """Select one historically usable vintage per economic observation date.

    Supply one series from ``Fred.revisions()`` or a caller-owned table with
    ``observation_date``, ``realtime_start``, ``realtime_end``, and ``value``.
    Dates accept Python dates, strict YYYY-MM-DD strings, or naive timestamps at
    midnight. Real-time intervals are inclusive and must not overlap for an
    observation. Snapshot metadata is rejected because clipped real-time bounds
    do not establish first availability. Values, including missing values, remain
    unchanged. Economic observation dates remain Python dates.

    ``decision_time`` must be timezone-aware. Each interval becomes available at
    ``next_session_open(realtime_start, calendar=calendar)`` and usable after the
    required nonnegative ``publication_lag``. Supply a timedelta or duration
    string, including an explicit zero when no additional delay is desired.
    Apply the same policy to the day after ``realtime_end`` for its exclusive
    expiration. The end date 9999-12-31 is unbounded. No row survives a validity
    gap. When several revision dates map to one open, use the latest active
    interval. This policy does not establish an exact historical release time.

    Exclude future economic observation dates using the calendar's local date
    at the decision. Return source columns plus UTC ``available_at``, ``usable_at``,
    and ``expires_at``; NaT expiration means unbounded. Sort by observation date
    and reset the index. Preserve historical series metadata as dated intervals,
    without presenting today's units as the selected vintage's units.
    Retained end bounds and metadata describe the supplied revision history. They
    may record later changes; do not use them as predictors known at the decision.

    Raise ValueError for invalid dates, intervals, timestamps, lags, columns,
    or unavailable calendar bounds. Calendar accuracy and bounds follow
    ``next_session_open``. Empty tables keep the required columns and UTC types.
    """
    required = {"observation_date", "realtime_start", "realtime_end", "value"}
    output_columns = {"available_at", "usable_at", "expires_at"}
    if not revisions.columns.is_unique:
        raise ValueError("revisions columns must be unique")
    if missing := required - set(revisions.columns):
        raise ValueError(f"revisions is missing required columns: {sorted(missing)}")
    if output_columns & set(revisions.columns):
        raise ValueError("revisions already contains vintage-selection output columns")
    original = metadata(revisions) if "persistra" in revisions.attrs else {}
    if original.get("mode") == "snapshot":
        raise ValueError("snapshot intervals do not establish availability; use Fred.revisions()")
    decision = _decision(decision_time)
    lag = _publication_lag(publication_lag)
    if not isinstance(calendar, str) or calendar not in xcals.get_calendar_names():
        raise ValueError(f"Unknown exchange calendar: {calendar!r}")
    try:
        local_day = decision.tz_convert(xcals.get_calendar(calendar).tz).date()
    except (CalendarError, ValueError, OverflowError) as exc:
        raise ValueError(f"Cannot obtain {calendar} timezone: {exc}") from None

    frame = revisions.copy()
    for column in ("observation_date", "realtime_start", "realtime_end"):
        frame[column] = pd.Series(
            [_calendar_date(value, column) for value in frame[column]],
            index=frame.index,
            dtype=object,
        )
    frame = frame.sort_values(["observation_date", "realtime_start"], ignore_index=True)
    if (frame["realtime_start"] > frame["realtime_end"]).any():
        raise ValueError("realtime_start must not follow realtime_end")
    previous_end = frame.groupby("observation_date", sort=False)["realtime_end"].shift()
    if (frame["realtime_start"] <= previous_end).any():
        raise ValueError("revision intervals must not overlap for an observation_date")

    frame = frame.loc[
        (frame["observation_date"] <= local_day) & (frame["realtime_start"] <= local_day)
    ].copy()
    expires_on = [
        None if value == date.max else value + timedelta(days=1) for value in frame["realtime_end"]
    ]
    boundaries = next_session_open([*frame["realtime_start"], *expires_on], calendar=calendar)
    frame["available_at"] = boundaries[: len(frame)]
    try:
        frame["usable_at"] = frame["available_at"] + lag
        frame["expires_at"] = boundaries[len(frame) :] + lag
    except (ValueError, OverflowError):
        raise ValueError(
            "publication_lag places a vintage boundary outside timestamp bounds"
        ) from None
    frame = frame.loc[
        (frame["usable_at"] <= decision)
        & (frame["expires_at"].isna() | (frame["expires_at"] > decision))
    ]
    frame = frame.drop_duplicates("observation_date", keep="last").reset_index(drop=True)
    details: dict[str, Any] = {"units": "unspecified"}
    if "series_metadata" in original:
        details.update(
            series_metadata=original["series_metadata"],
            units="see series_metadata real-time intervals",
        )
    return _derived_metadata(
        frame,
        "selected_vintages",
        source=revisions,
        decision_time=decision.isoformat(),
        calendar=calendar,
        publication_lag=str(lag),
        availability_policy="first session open after the complete local real-time start date",
        expiration_policy="exclusive; same availability policy on the day after realtime_end",
        time_semantics="date-only availability policy; not exact intraday release times",
        **details,
    )


def _calendar_date(value: object, name: str) -> date:
    try:
        if type(value) is date:
            return value
        if isinstance(value, str):
            result = date.fromisoformat(value)
            if result.isoformat() == value:
                return result
        if isinstance(value, datetime) and value.tzinfo is None:
            result = value.date()
            if value == datetime.combine(result, time()):
                return result
    except (ValueError, TypeError, OverflowError):
        pass
    raise ValueError(f"{name} must contain valid date-only values or ISO YYYY-MM-DD strings")


def _decision(value: datetime | str) -> pd.Timestamp:
    try:
        if not isinstance(value, datetime | str):
            raise ValueError
        result = pd.Timestamp(value)
        if not isinstance(result, pd.Timestamp) or result.tzinfo is None:
            raise ValueError
        return cast(pd.Timestamp, result.tz_convert("UTC"))
    except (ValueError, TypeError, OverflowError):
        raise ValueError("decision_time must be a timezone-aware timestamp") from None


def _publication_lag(value: timedelta | str) -> pd.Timedelta:
    try:
        if not isinstance(value, timedelta | str):
            raise ValueError
        result = pd.Timedelta(value)
        if not isinstance(result, pd.Timedelta) or result < pd.Timedelta(0):
            raise ValueError
        return result
    except (ValueError, TypeError, OverflowError):
        raise ValueError("publication_lag must be an explicit nonnegative duration") from None
