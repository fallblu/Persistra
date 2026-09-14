"""Map date-only availability to exchange session opens."""

import math
import re
from collections.abc import Sequence
from datetime import date
from typing import cast

import exchange_calendars as xcals
import pandas as pd
from exchange_calendars.errors import CalendarError


def next_session_open(
    dates: pd.Series | pd.Index | Sequence[date | str | None],
    *,
    calendar: str = "XNYS",
) -> pd.DatetimeIndex:
    """Return the first session open after each complete local calendar date.

    Accept ISO YYYY-MM-DD strings, Python dates, and naive timestamps at midnight.
    Interpret dates in the exchange's timezone. Missing dates remain NaT. Preserve
    input order and duplicates, and return UTC timestamps. An empty input returns
    an empty UTC index. This is a conservative availability convention, not an
    estimate of an actual release time.

    Use the exchange_calendars schedule, including holidays and daylight saving
    time. For an overnight session, compare the local date of its actual open,
    rather than its session label. XNYS is the default US equity calendar.

    Build the calendar from the earliest input through 31 days after the latest.
    Raise ValueError for invalid dates or calendars, unsupported calendar bounds,
    or an unavailable next open within that window. Calendar accuracy depends on
    the installed exchange_calendars rules; early historical dates may be less
    accurate even where the calendar declares no historical bound.
    """
    if not isinstance(calendar, str) or calendar not in xcals.get_calendar_names():
        raise ValueError(f"Unknown exchange calendar: {calendar!r}")
    if isinstance(dates, (str, bytes)):
        raise ValueError("dates must be a sequence of calendar dates")

    parsed = []
    for value in dates:
        if (
            value is None
            or value is pd.NaT
            or value is pd.NA
            or (isinstance(value, float) and math.isnan(value))
        ):
            parsed.append(pd.NaT)
            continue
        if not isinstance(value, (date, str)) or (
            isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None
        ):
            raise ValueError("dates must contain ISO YYYY-MM-DD strings or date-only values")
        try:
            timestamp = pd.Timestamp(value)
            if (
                not isinstance(timestamp, pd.Timestamp)
                or timestamp.tzinfo is not None
                or timestamp != timestamp.normalize()
            ):
                raise ValueError
            timestamp = timestamp.as_unit("ns")
        except (TypeError, ValueError, OverflowError):
            raise ValueError(
                "dates must contain valid, naive calendar dates within pandas nanosecond bounds"
            ) from None
        parsed.append(timestamp)

    normalized = pd.DatetimeIndex(parsed)
    valid = normalized.dropna()
    if valid.empty:
        return pd.DatetimeIndex([pd.NaT] * len(normalized), tz="UTC")
    try:
        start = cast(pd.Timestamp, valid.min())
        end = cast(pd.Timestamp, cast(pd.Timestamp, valid.max()) + pd.Timedelta(days=31))
        exchange = xcals.get_calendar(calendar, start=start, end=end)
    except (CalendarError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"Cannot construct {calendar} calendar for dates and 31-day padding: {exc}"
        ) from None

    opens = pd.DatetimeIndex(exchange.opens)
    local_dates = pd.DatetimeIndex([value.date() for value in opens.tz_convert(exchange.tz)])
    positions = local_dates.searchsorted(valid, side="right")
    if (positions >= len(opens)).any():
        raise ValueError(f"No {calendar} session open within 31 days after an input date")
    matched = iter(opens.take(positions))
    return pd.DatetimeIndex(
        [pd.NaT if missing else next(matched) for missing in normalized.isna()], tz="UTC"
    )
