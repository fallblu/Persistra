"""Check historical vintage selection and conservative release boundaries."""

from datetime import date, timedelta

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from persistra.metadata import metadata
from persistra.vintages import select_vintages


def _revisions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "observation_date": [date(2021, 1, 1)] * 2,
            "realtime_start": [date(2021, 7, 1), date(2021, 7, 2)],
            "realtime_end": [date(2021, 7, 1), date.max],
            "value": [100.0, 110.0],
        }
    )


@pytest.mark.parametrize(
    ("decision", "values"),
    [
        ("2021-07-02 13:29:59Z", []),
        ("2021-07-02 13:30Z", [100.0]),
        ("2021-07-06 13:29:59Z", [100.0]),
        ("2021-07-06 13:30Z", [110.0]),
    ],
)
def test_vintage_changes_at_the_conservative_session_boundary(decision: str, values: list) -> None:
    result = select_vintages(_revisions(), decision, publication_lag="0s")
    assert result["value"].tolist() == values


def test_lag_delays_both_availability_and_expiration() -> None:
    revisions = _revisions()
    before = select_vintages(revisions, "2021-07-06 13:34:59Z", publication_lag="5min")
    after = select_vintages(revisions, "2021-07-06 13:35Z", publication_lag="5min")
    assert before["value"].tolist() == [100.0]
    assert before.loc[0, "expires_at"] == pd.Timestamp("2021-07-06 13:35Z")
    assert after["value"].tolist() == [110.0]
    assert after.loc[0, "available_at"] == pd.Timestamp("2021-07-06 13:30Z")
    assert after.loc[0, "usable_at"] == pd.Timestamp("2021-07-06 13:35Z")
    assert pd.isna(after.loc[0, "expires_at"])


def test_future_revisions_do_not_change_a_past_selection() -> None:
    revisions = _revisions()
    future = pd.DataFrame(
        {
            "observation_date": [date(2021, 4, 1)],
            "realtime_start": [date(2300, 1, 1)],
            "realtime_end": [date.max],
            "value": [999.0],
        }
    )
    expected = select_vintages(revisions, "2021-07-02 14:00Z", publication_lag="0s")
    result = select_vintages(
        pd.concat([revisions, future]), "2021-07-02 14:00Z", publication_lag="0s"
    )
    assert_frame_equal(result, expected)


def test_weekend_intervals_select_the_latest_vintage_at_the_shared_open() -> None:
    revisions = pd.DataFrame(
        {
            "observation_date": [date(2024, 1, 1)] * 3,
            "realtime_start": ["2024-01-05", "2024-01-06", "2024-01-07"],
            "realtime_end": ["2024-01-05", "2024-01-06", "9999-12-31"],
            "value": [1.0, 2.0, 3.0],
        }
    )
    result = select_vintages(revisions, "2024-01-08 14:30Z", publication_lag="0s")
    assert result["value"].tolist() == [3.0]
    assert result["realtime_start"].tolist() == [date(2024, 1, 7)]


def test_expired_vintage_does_not_survive_a_gap() -> None:
    revisions = _revisions()
    revisions.loc[1, "realtime_start"] = date(2021, 7, 7)
    before_gap = select_vintages(revisions, "2021-07-06 13:29Z", publication_lag="0s")
    in_gap = select_vintages(revisions, "2021-07-06 13:30Z", publication_lag="0s")
    assert before_gap["value"].tolist() == [100.0]
    assert in_gap.empty


def test_missing_vintage_value_does_not_fall_back_to_older_value() -> None:
    revisions = _revisions()
    revisions.loc[1, "value"] = float("nan")
    result = select_vintages(revisions, "2021-07-06 13:30Z", publication_lag="0s")
    assert len(result) == 1
    assert pd.isna(result.loc[0, "value"])


def test_ancient_observation_dates_remain_python_dates_and_local_future_dates_are_excluded() -> (
    None
):
    revisions = pd.DataFrame(
        {
            "observation_date": [date(2021, 7, 7), date(1500, 1, 1), date(2021, 7, 6)],
            "realtime_start": [date(2021, 7, 1)] * 3,
            "realtime_end": [date.max] * 3,
            "value": [3.0, 1.0, 2.0],
        }
    )
    result = select_vintages(revisions, "2021-07-07 01:00Z", publication_lag=timedelta(0))
    assert result["observation_date"].tolist() == [date(1500, 1, 1), date(2021, 7, 6)]
    assert type(result.loc[0, "observation_date"]) is date


def test_metadata_preserves_dated_interpretation_without_flat_current_units() -> None:
    revisions = _revisions()
    intervals = [{"realtime_start": "2021-01-01", "units": "old units"}]
    revisions.attrs["persistra"] = {
        "provider": "fred",
        "dataset": "economic_observations",
        "retrieved_at": "2026-09-12T00:00:00+00:00",
        "mode": "revisions",
        "units": "today's units",
        "series_metadata": intervals,
    }
    result = select_vintages(revisions, "2021-07-06 13:30Z", publication_lag="0s")
    interpretation = metadata(result)
    assert interpretation["units"] == "see series_metadata real-time intervals"
    assert interpretation["series_metadata"] == intervals
    assert interpretation["dataset"] == "selected_vintages"


def test_snapshot_bounds_are_rejected() -> None:
    revisions = _revisions()
    revisions.attrs["persistra"] = {
        "provider": "fred",
        "dataset": "economic_observations",
        "retrieved_at": "2026-09-12T00:00:00+00:00",
        "mode": "snapshot",
    }
    with pytest.raises(ValueError, match="snapshot intervals"):
        select_vintages(revisions, "2021-07-06 13:30Z", publication_lag="0s")


@pytest.mark.parametrize("kind", ["overlap", "backwards"])
def test_invalid_intervals_are_rejected(kind: str) -> None:
    revisions = _revisions()
    if kind == "overlap":
        revisions.loc[0, "realtime_end"] = date(2021, 7, 2)
    else:
        revisions.loc[0, "realtime_end"] = date(2021, 6, 30)
    with pytest.raises(ValueError, match="overlap|must not follow"):
        select_vintages(revisions, "2021-07-06 13:30Z", publication_lag="0s")


@pytest.mark.parametrize(
    "value", [None, "01/01/2021", "2021-01-01T00:00:00", pd.Timestamp("2021-01-01 12:00")]
)
def test_interval_columns_require_date_only_values(value: object) -> None:
    revisions = _revisions()
    revisions.loc[0, "realtime_start"] = value
    with pytest.raises(ValueError, match="realtime_start must contain"):
        select_vintages(revisions, "2021-07-06 13:30Z", publication_lag="0s")


@pytest.mark.parametrize("lag", ["-1s", "NaT", 0, None])
def test_invalid_or_implicit_lags_are_rejected(lag: object) -> None:
    with pytest.raises(ValueError, match="publication_lag"):
        select_vintages(_revisions(), "2021-07-06 13:30Z", publication_lag=lag)  # type: ignore[arg-type]


@pytest.mark.parametrize("decision", ["2021-07-06", "2021-07-06 13:30", "NaT"])
def test_naive_or_missing_decision_is_rejected(decision: str) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        select_vintages(_revisions(), decision, publication_lag="0s")


def test_empty_input_keeps_utc_boundary_columns() -> None:
    result = select_vintages(_revisions().iloc[:0], "2021-07-06 13:30Z", publication_lag="0s")
    assert result.empty
    for column in ("available_at", "usable_at", "expires_at"):
        assert isinstance(result[column].dtype, pd.DatetimeTZDtype)
        assert str(result[column].dt.tz) == "UTC"
