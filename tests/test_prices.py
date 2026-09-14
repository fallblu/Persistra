"""Check split units and availability with small raw research windows."""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from persistra.metadata import metadata
from persistra.prices import split_normalize


def _history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-06-03T20:00Z", "2024-06-04T13:30Z"]),
            "available_at": pd.to_datetime(["2024-06-03T20:01Z", "2024-06-04T13:31Z"]),
            "open_raw": [100.0, 50.0],
            "high_raw": [102.0, 51.0],
            "low_raw": [98.0, 49.0],
            "close_raw": [100.0, 50.0],
            "volume_raw": [1000, 2000],
            "provider_adjusted_close": [20.0, 20.0],
        },
        index=[10, 20],
    )


def _splits() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "effective_at": pd.to_datetime(["2024-06-04T13:30Z"]),
            "available_at": pd.to_datetime(["2024-06-03T12:00Z"]),
            "split_factor": [2.0],
        }
    )


def test_two_for_one_split_halves_prior_price_and_doubles_prior_volume() -> None:
    history = _history()
    events = _splits()
    original_history = history.copy(deep=True)
    original_events = events.copy(deep=True)

    result = split_normalize(history, events, decision_time="2024-06-04T13:31Z")

    assert result["split_factor_applied"].tolist() == [2.0, 1.0]
    assert result["close_raw_split_normalized"].tolist() == [50.0, 50.0]
    assert result["volume_raw_split_normalized"].tolist() == [2000.0, 2000.0]
    assert result["close_raw_split_normalized"].pct_change().iloc[1] == 0.0
    assert_frame_equal(result[history.columns], history)
    assert_frame_equal(history, original_history)
    assert_frame_equal(events, original_events)
    assert "provider_adjusted_close_split_normalized" not in result


def test_future_events_and_future_history_do_not_change_an_earlier_decision() -> None:
    history = _history()
    future_row = history.iloc[[-1]].copy()
    future_row.index = [30]
    future_row["timestamp"] = pd.Timestamp("2024-06-06T20:00Z")
    future_row["available_at"] = pd.Timestamp("2024-06-06T20:01Z")
    future_events = pd.DataFrame(
        {
            "effective_at": pd.to_datetime(["2024-06-05T13:30Z", "2024-06-03T13:30Z"]),
            "available_at": pd.to_datetime(["2024-06-01T12:00Z", "2024-06-05T12:00Z"]),
            "split_factor": [10.0, 5.0],
        }
    )
    decision = "2024-06-04T13:31Z"

    baseline = split_normalize(history, _splits(), decision_time=decision)
    extended = split_normalize(
        pd.concat([history, future_row]),
        pd.concat([_splits(), future_events], ignore_index=True),
        decision_time=decision,
    )

    assert_frame_equal(extended, baseline)


def test_history_availability_and_effective_boundaries_are_inclusive() -> None:
    before = split_normalize(_history(), _splits(), decision_time="2024-06-04T13:29Z")
    assert before.index.tolist() == [10]
    assert before["close_raw_split_normalized"].tolist() == [100.0]

    effective = split_normalize(_history(), _splits(), decision_time="2024-06-04T13:30Z")
    assert effective.index.tolist() == [10]
    assert effective["close_raw_split_normalized"].tolist() == [50.0]

    available = split_normalize(_history(), _splits(), decision_time="2024-06-04T13:31Z")
    assert available.index.tolist() == [10, 20]
    assert available["close_raw_split_normalized"].tolist() == [50.0, 50.0]


def test_event_availability_boundary_applies_a_late_known_split() -> None:
    events = _splits()
    events["available_at"] = pd.Timestamp("2024-06-05T12:00Z")
    before = split_normalize(_history(), events, decision_time="2024-06-05T11:59Z")
    at = split_normalize(_history(), events, decision_time="2024-06-05T12:00Z")
    assert before["close_raw_split_normalized"].tolist() == [100.0, 50.0]
    assert at["close_raw_split_normalized"].tolist() == [50.0, 50.0]


def test_multiple_and_reverse_splits_compose_only_after_each_row() -> None:
    events = pd.concat(
        [
            _splits(),
            pd.DataFrame(
                {
                    "effective_at": pd.to_datetime(["2024-06-05T13:30Z"]),
                    "available_at": pd.to_datetime(["2024-06-05T12:00Z"]),
                    "split_factor": [0.25],
                }
            ),
        ],
        ignore_index=True,
    ).iloc[::-1]
    result = split_normalize(_history(), events, decision_time="2024-06-05T13:30Z")
    assert result["split_factor_applied"].tolist() == [0.5, 0.25]
    assert result["close_raw_split_normalized"].tolist() == [200.0, 200.0]
    assert result["volume_raw_split_normalized"].tolist() == [500.0, 500.0]


def test_missing_values_and_custom_price_column_without_volume_are_preserved() -> None:
    history = _history().rename(columns={"close_raw": "price"})
    history["price"] = pd.Series([100.0, pd.NA], index=history.index, dtype="Float64")
    history["volume_raw"] = pd.Series([pd.NA, 0], index=history.index, dtype="Int64")
    result = split_normalize(
        history,
        _splits(),
        decision_time="2024-06-04T13:31Z",
        price_columns=["price"],
        volume_column=None,
    )
    assert result["price_split_normalized"].iloc[0] == 50.0
    assert pd.isna(result["price_split_normalized"].iloc[1])
    assert "volume_raw_split_normalized" not in result
    with_volume = split_normalize(
        history, _splits(), decision_time="2024-06-04T13:31Z", price_columns=["price"]
    )
    assert pd.isna(with_volume["volume_raw_split_normalized"].iloc[0])
    assert with_volume["volume_raw_split_normalized"].iloc[1] == 0.0


def test_empty_events_leave_raw_units_and_empty_windows_keep_the_schema() -> None:
    no_events = pd.DataFrame(columns=["effective_at", "available_at", "split_factor"])
    result = split_normalize(_history(), no_events, decision_time="2024-06-04T13:31Z")
    assert result["split_factor_applied"].tolist() == [1.0, 1.0]
    assert result["close_raw_split_normalized"].tolist() == [100.0, 50.0]
    empty = split_normalize(_history(), no_events, decision_time="2024-06-01T12:00Z")
    assert empty.empty
    assert empty.columns.equals(result.columns)
    empty_input = split_normalize(_history().iloc[:0], no_events, decision_time="2024-06-01T12:00Z")
    assert empty_input.empty
    assert empty_input.columns.equals(result.columns)


def test_aware_timestamp_strings_and_timezones_are_compared_as_instants() -> None:
    history = _history()
    history["timestamp"] = ["2024-06-03T16:00:00-04:00", "2024-06-04T09:30:00-04:00"]
    history["available_at"] = ["2024-06-03T16:01:00-04:00", "2024-06-04T09:31:00-04:00"]
    result = split_normalize(history, _splits(), decision_time="2024-06-04T09:31:00-04:00")
    assert str(result["timestamp"].dt.tz) == "UTC"
    assert result["close_raw_split_normalized"].tolist() == [50.0, 50.0]


@pytest.mark.parametrize("invalid", ["2024-06-04", date(2024, 6, 4), pd.NaT, 1717500000])
def test_decision_time_requires_an_explicit_timezone(invalid: object) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        split_normalize(_history(), _splits(), decision_time=invalid)  # type: ignore[arg-type]


@pytest.mark.parametrize("column", ["timestamp", "available_at"])
def test_history_times_require_explicit_availability_and_timezones(column: str) -> None:
    history = _history()
    history[column] = history[column].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        split_normalize(history, _splits(), decision_time="2024-06-04T13:31Z")
    with pytest.raises(ValueError, match="missing required columns"):
        split_normalize(
            _history().drop(columns=column), _splits(), decision_time="2024-06-04T13:31Z"
        )


@pytest.mark.parametrize("column", ["effective_at", "available_at"])
def test_event_times_require_explicit_availability_and_timezones(column: str) -> None:
    events = _splits()
    events[column] = events[column].dt.tz_localize(None)
    with pytest.raises(ValueError, match="timezone-aware"):
        split_normalize(_history(), events, decision_time="2024-06-04T13:31Z")


def test_duplicate_event_times_and_disordered_history_fail() -> None:
    with pytest.raises(ValueError, match="effective_at must be unique"):
        split_normalize(
            _history(), pd.concat([_splits(), _splits()]), decision_time="2024-06-04T13:31Z"
        )
    with pytest.raises(ValueError, match="timestamp must be unique and increasing"):
        split_normalize(_history().iloc[::-1], _splits(), decision_time="2024-06-04T13:31Z")
    with pytest.raises(ValueError, match="timestamp must be unique and increasing"):
        split_normalize(
            pd.concat([_history().iloc[:1], _history().iloc[:1]]),
            _splits(),
            decision_time="2024-06-04T13:31Z",
        )


@pytest.mark.parametrize("factor", [0.0, -2.0, float("inf"), float("nan"), True])
def test_invalid_split_factors_cannot_change_research_units(factor: object) -> None:
    events = _splits().assign(split_factor=factor)
    with pytest.raises(ValueError, match="split_factor"):
        split_normalize(_history(), events, decision_time="2024-06-04T13:31Z")


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("close_raw", float("inf")),
        ("close_raw", 0.0),
        ("volume_raw", -1.0),
        ("close_raw", pd.Timestamp("2024-01-01")),
        ("close_raw", pd.Timedelta(days=1)),
    ],
)
def test_invalid_raw_prices_and_volume_fail(column: str, value: object) -> None:
    history = _history().assign(**{column: value})
    with pytest.raises(ValueError, match=column):
        split_normalize(history, _splits(), decision_time="2024-06-04T13:31Z")


def test_unrepresentable_normalized_prices_fail_instead_of_returning_infinity() -> None:
    events = _splits().assign(split_factor=1e-308)
    with pytest.raises(ValueError, match="normalization overflowed"):
        split_normalize(_history(), events, decision_time="2024-06-04T13:31Z")


def test_existing_output_columns_cannot_be_silently_overwritten() -> None:
    history = _history().assign(close_raw_split_normalized=999.0)
    with pytest.raises(ValueError, match="already contains"):
        split_normalize(history, _splits(), decision_time="2024-06-04T13:31Z")


def test_derived_split_metadata_and_raw_fields_survive_parquet(tmp_path: Path) -> None:
    history = _history()
    history.attrs["persistra"] = {
        "provider": "caller",
        "dataset": "raw_bars",
        "retrieved_at": "2024-06-04T14:00:00+00:00",
        "currency": "USD",
        "session": "regular",
        "units": "raw share units",
    }
    result = split_normalize(history, _splits(), decision_time="2024-06-04T13:31Z")
    path = tmp_path / "window.parquet"
    result.to_parquet(path, engine="pyarrow")
    restored = pd.read_parquet(path, engine="pyarrow")
    assert_frame_equal(restored, result)
    details = metadata(restored)
    assert details["decision_time"] == "2024-06-04T13:31:00+00:00"
    assert details["factor_convention"] == "new shares per old share"
    assert details["dividends"] == "excluded"
    assert details["currency"] == "USD"
    assert details["session"] == "regular"
    assert details["normalized_volume_units"] == "decision-time shares"
    assert "units" not in details
