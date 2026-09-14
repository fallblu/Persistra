"""Check conservative availability against real exchange holiday rules."""

from datetime import date, datetime

import pandas as pd
import pytest
from pandas.testing import assert_index_equal

from persistra.calendars import next_session_open


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("2021-07-02", "2021-07-06 13:30Z"),
        ("2021-07-05", "2021-07-06 13:30Z"),
        ("2022-04-14", "2022-04-18 13:30Z"),
        ("2022-06-17", "2022-06-21 13:30Z"),
        ("2021-06-17", "2021-06-18 13:30Z"),
        ("2024-01-04", "2024-01-05 14:30Z"),
        ("2024-03-08", "2024-03-11 13:30Z"),
        ("1990-01-04", "1990-01-05 14:30Z"),
    ],
)
def test_next_open_respects_holidays_dst_and_explicit_history(source: str, expected: str) -> None:
    result = next_session_open([source])
    assert_index_equal(result, pd.DatetimeIndex([expected]).as_unit("ns"))


def test_dates_keep_order_duplicates_and_missingness() -> None:
    dates = pd.Series(
        [date(2021, 7, 6), None, "2021-07-02", pd.NaT, pd.Timestamp("2021-07-06"), pd.NA]
    )
    result = next_session_open(dates)
    expected = pd.DatetimeIndex(
        ["2021-07-07 13:30Z", None, "2021-07-06 13:30Z", None, "2021-07-07 13:30Z", None]
    )
    assert_index_equal(result, expected.as_unit("ns"))


@pytest.mark.parametrize("dates", [[], [None, pd.NaT, float("nan")]])
def test_empty_and_missing_inputs_return_utc(dates: list) -> None:
    result = next_session_open(dates)
    assert_index_equal(result, pd.DatetimeIndex([pd.NaT] * len(dates), tz="UTC"))


def test_overnight_session_must_open_on_a_later_local_calendar_date() -> None:
    result = next_session_open(pd.Index(["2024-01-08"]), calendar="CMES")
    # Tuesday's labeled session opens on Monday evening, before Monday is complete.
    assert_index_equal(result, pd.DatetimeIndex(["2024-01-09 23:00Z"]).as_unit("ns"))


@pytest.mark.parametrize(
    "value",
    [
        "2024-1-8",
        "01/08/2024",
        "2024-02-30",
        "2024-01-08T00:00:00",
        "2024-01-08T12:00:00Z",
        pd.Timestamp("2024-01-08 12:00"),
        pd.Timestamp("2024-01-08", tz="UTC"),
        datetime(2024, 1, 8, 12),
        20240108,
        "1000-01-01",
        "9999-12-31",
    ],
)
def test_invalid_or_intraday_dates_are_not_silently_coerced(value: object) -> None:
    with pytest.raises(ValueError, match="dates must contain"):
        next_session_open(pd.Series([value]))


def test_padding_beyond_nanosecond_bounds_fails_clearly() -> None:
    with pytest.raises(ValueError, match="calendar for dates and 31-day padding"):
        next_session_open(["2262-04-01"])


def test_calendar_declared_history_bound_is_not_bypassed() -> None:
    with pytest.raises(ValueError, match="Cannot construct XSHG calendar"):
        next_session_open(["1989-01-04"], calendar="XSHG")


@pytest.mark.parametrize("dates", [[], ["2024-01-08"]])
def test_unknown_calendar_fails_even_for_empty_input(dates: list[str]) -> None:
    with pytest.raises(ValueError, match="Unknown exchange calendar"):
        next_session_open(dates, calendar="INVALID")


def test_scalar_string_is_not_a_date_sequence() -> None:
    with pytest.raises(ValueError, match="dates must be a sequence"):
        next_session_open("2024-01-08")
