"""Hand-check causal selection, revision order, and stale or missing values."""

from datetime import timedelta
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from persistra.alignment import align_available
from persistra.metadata import metadata


def _observations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "observation_time": [
                "2024-01-02T14:00Z",
                "2024-01-02T14:01Z",
                "2024-01-02T14:00Z",
                "2024-01-02T14:01Z",
            ],
            "available_at": [
                "2024-01-02T14:00:05Z",
                "2024-01-02T14:01:05Z",
                "2024-01-02T14:02:05Z",
                "2024-01-02T14:03:05Z",
            ],
            "value": [10.0, 20.0, 11.0, 21.0],
        }
    )


def test_lag_boundary_and_late_revision_do_not_regress_economic_time() -> None:
    decisions = [
        "2024-01-02T14:00:09Z",
        "2024-01-02T14:00:10Z",
        "2024-01-02T14:01:10Z",
        "2024-01-02T14:02:10Z",
        "2024-01-02T14:03:10Z",
    ]
    result = align_available(
        _observations().iloc[::-1], decisions, publication_lag="5s", max_staleness=None
    )
    assert pd.isna(result.iloc[0]["value"])
    assert result["value"].iloc[1:].tolist() == [10.0, 20.0, 20.0, 21.0]
    assert result.iloc[-1]["observation_time"] == pd.Timestamp("2024-01-02T14:01Z")
    assert result.iloc[-1]["available_at"] == pd.Timestamp("2024-01-02T14:03:05Z")
    assert result.iloc[-1]["usable_at"] == pd.Timestamp("2024-01-02T14:03:10Z")


def test_revision_does_not_restart_staleness_clock_and_limit_equality_is_allowed() -> None:
    result = align_available(
        _observations(),
        ["2024-01-02T14:03:10Z", "2024-01-02T14:03:11Z"],
        publication_lag="5s",
        max_staleness=timedelta(minutes=2, seconds=10),
    )
    assert result["stale"].tolist() == [False, True]
    assert result.iloc[0]["value"] == 21.0
    assert pd.isna(result.iloc[1]["value"])
    assert result.iloc[1]["age"] == pd.Timedelta("2min11s")
    assert result.iloc[1]["available_at"] == pd.Timestamp("2024-01-02T14:03:05Z")


def test_missing_latest_value_remains_missing_and_unknown_availability_is_excluded() -> None:
    rows = _observations()
    rows.loc[1, "value"] = float("nan")
    rows.loc[3, "available_at"] = None
    result = align_available(rows, ["2024-01-02T14:10Z"], publication_lag="0s", max_staleness=None)
    assert pd.isna(result.iloc[0]["value"])
    assert result.iloc[0]["observation_time"] == pd.Timestamp("2024-01-02T14:01Z")
    assert result.iloc[0]["available_at"] == pd.Timestamp("2024-01-02T14:01:05Z")
    assert not result.iloc[0]["stale"]


def test_future_economic_observation_is_not_selected_when_announced_early() -> None:
    rows = _observations().iloc[:2].copy()
    rows.loc[1, "available_at"] = "2024-01-02T13:00Z"
    result = align_available(
        rows,
        ["2024-01-02T14:00:59Z", "2024-01-02T14:01:00Z"],
        publication_lag="0s",
        max_staleness=None,
    )
    assert result["value"].tolist() == [10.0, 20.0]


def test_same_eligibility_time_selects_latest_economic_time_and_revision() -> None:
    rows = _observations().iloc[:2].copy()
    rows["available_at"] = "2024-01-02T13:00Z"
    rows.loc[2] = ["2024-01-02T14:01Z", "2024-01-02T13:01Z", 22.0]
    result = align_available(rows, ["2024-01-02T14:01Z"], publication_lag="0s", max_staleness=None)
    assert result.iloc[0]["value"] == 22.0


def test_appending_future_observations_and_revisions_leaves_past_answers_unchanged() -> None:
    rows = _observations()
    before = rows.copy(deep=True)
    decisions = pd.date_range("2024-01-02T14:00Z", periods=3, freq="min")
    initial = align_available(rows.iloc[:2], decisions, publication_lag="0s", max_staleness="1h")
    later = align_available(rows, decisions, publication_lag="0s", max_staleness="1h")
    assert_frame_equal(initial, later)
    assert_frame_equal(before, rows)


def test_inputs_in_different_timezones_align_to_same_utc_instant() -> None:
    rows = pd.DataFrame(
        {
            "observation_time": [pd.Timestamp("2024-01-02T09:00", tz="America/New_York")],
            "available_at": ["2024-01-02T15:00:05+01:00"],
            "value": [-1.0],
        }
    )
    result = align_available(
        rows, ["2024-01-02T06:00:05-08:00"], publication_lag="0s", max_staleness="5s"
    )
    assert result.iloc[0]["value"] == -1.0
    assert isinstance(result.index, pd.DatetimeIndex)
    assert str(result.index.tz) == "UTC"
    assert result.iloc[0]["age"] == pd.Timedelta("5s")


@pytest.mark.parametrize("which", ["observations", "decisions", "unknown_availability"])
def test_empty_or_unavailable_input_has_explicit_missing_results(which: str) -> None:
    rows = _observations()
    decisions = ["2024-01-02T14:10Z"]
    if which == "observations":
        rows = pd.DataFrame(columns=rows.columns)
    elif which == "decisions":
        decisions = []
    else:
        rows["available_at"] = pd.NaT
    result = align_available(rows, decisions, publication_lag="0s", max_staleness="1h")
    assert len(result) == len(decisions)
    assert pd.Series(result["value"]).isna().all()
    assert not pd.Series(result["stale"]).any()
    assert isinstance(result.index, pd.DatetimeIndex)
    assert str(result.index.tz) == "UTC"


@pytest.mark.parametrize("column", ["observation_time", "available_at"])
def test_date_labels_cannot_silently_become_availability_instants(column: str) -> None:
    rows = _observations()
    rows.loc[0, column] = "2024-01-02"
    with pytest.raises(ValueError, match="timezone-aware"):
        align_available(rows, [], publication_lag="0s", max_staleness=None)


@pytest.mark.parametrize("decisions", [["2024-01-02"], [0], [None], ["NaT"]])
def test_decisions_require_explicit_aware_instants(decisions: list) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        align_available(_observations(), decisions, publication_lag="0s", max_staleness=None)


@pytest.mark.parametrize(
    "decisions",
    [
        ["2024-01-02T14:00Z", "2024-01-02T14:00Z"],
        ["2024-01-02T14:01Z", "2024-01-02T14:00Z"],
    ],
)
def test_decisions_must_be_unique_and_chronological(decisions: list[str]) -> None:
    with pytest.raises(ValueError, match="unique and increasing"):
        align_available(_observations(), decisions, publication_lag="0s", max_staleness=None)


def test_duplicate_vintage_key_is_ambiguous() -> None:
    rows = pd.concat([_observations(), _observations().iloc[:1]])
    with pytest.raises(ValueError, match="pairs must be unique"):
        align_available(rows, [], publication_lag="0s", max_staleness=None)


@pytest.mark.parametrize("duration", ["-1s", "NaT", "bad", 1, True, float("nan")])
@pytest.mark.parametrize("argument", ["publication_lag", "max_staleness"])
def test_durations_are_explicit_and_nonnegative(duration: object, argument: str) -> None:
    arguments = {"publication_lag": "0s", "max_staleness": "1h", argument: duration}
    with pytest.raises(ValueError, match=argument):
        align_available(_observations(), [], **arguments)


@pytest.mark.parametrize(
    "values", [[float("inf")] * 4, [True] * 4, [1j] * 4, pd.date_range("2024-01-01", periods=4)]
)
def test_values_cannot_contain_nonfinite_numbers_or_implicit_datetime_numbers(values) -> None:
    rows = _observations()
    rows["value"] = values
    with pytest.raises(ValueError, match="value must"):
        align_available(rows, [], publication_lag="0s", max_staleness=None)


def test_parquet_preserves_decision_index_age_and_interpretation(tmp_path: Path) -> None:
    result = align_available(
        _observations(),
        ["2024-01-02T14:00Z", "2024-01-02T14:10Z"],
        publication_lag="5s",
        max_staleness="1h",
    )
    path = tmp_path / "aligned.parquet"
    result.to_parquet(path, engine="pyarrow", index=True)
    restored = pd.read_parquet(path, engine="pyarrow")
    assert_frame_equal(restored, result)
    assert metadata(restored) == metadata(result)
