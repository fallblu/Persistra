"""Check strict purging, evaluation boundaries, and positional fold windows."""

from datetime import date

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_index_equal

from persistra.labels import forward_returns
from persistra.splits import chronological_split, walk_forward_splits


def _labels(length: int = 13, horizon: int = 2) -> pd.DataFrame:
    return forward_returns(
        pd.Series(range(100, 100 + length), index=pd.date_range("2026-01-05", periods=length)),
        horizon=horizon,
        price_kind="split_normalized_price",
    )


def test_chronological_split_purges_endpoint_equality_at_both_boundaries() -> None:
    labels = _labels()
    times = pd.DatetimeIndex(labels.index)
    original = labels.copy(deep=True)
    train, evaluation = chronological_split(
        labels, evaluation_start="2026-01-10", evaluation_end="2026-01-15"
    )
    assert_index_equal(train, times[:3])
    assert_index_equal(evaluation, times[5:8])
    _, unbounded = chronological_split(labels, evaluation_start="2026-01-10")
    assert_index_equal(unbounded, times[5:11])
    assert_frame_equal(labels, original)


def test_missing_returns_and_endpoints_are_excluded_without_dropping_source_rows() -> None:
    labels = _labels()
    times = pd.DatetimeIndex(labels.index)
    labels.loc[times[1], "forward_return"] = float("nan")
    labels.loc[times[6], "label_end"] = pd.NaT
    train, evaluation = chronological_split(
        labels, evaluation_start="2026-01-10", evaluation_end="2026-01-15"
    )
    assert_index_equal(train, times[[0, 2]])
    assert_index_equal(evaluation, times[[5, 7]])
    assert len(labels) == 13


def test_varying_horizons_are_purged_by_actual_endpoints_across_date_gaps() -> None:
    times = pd.DatetimeIndex(
        ["2026-01-05", "2026-01-06", "2026-01-09", "2026-01-14", "2026-01-20", "2026-02-01"]
    )
    labels = pd.DataFrame(
        {
            "forward_return": [0.1] * 6,
            "label_end": pd.to_datetime(
                ["2026-01-09", "2026-01-20", "2026-01-14", "2026-01-20", "2026-02-01", "2026-02-02"]
            ),
        },
        index=times,
    )
    train, evaluation = chronological_split(
        labels, evaluation_start="2026-01-14", evaluation_end="2026-02-01"
    )
    assert_index_equal(train, times[[0]])
    assert_index_equal(evaluation, times[[3]])


def test_date_keys_are_preserved() -> None:
    labels = _labels()
    dates = pd.Index([value.date() for value in labels.index], name="date")
    labels.index = dates
    train, evaluation = chronological_split(labels, evaluation_start=date(2026, 1, 10))
    assert_index_equal(train, dates[:3])
    assert_index_equal(evaluation, dates[5:11])


def test_boundaries_can_use_an_equivalent_aware_timezone() -> None:
    labels = _labels()
    times = pd.DatetimeIndex(labels.index).tz_localize("America/New_York")
    labels.index = times
    labels["label_end"] = labels["label_end"].dt.tz_localize("America/New_York")
    start = "2026-01-10 05:00+00:00"
    train, evaluation = chronological_split(labels, evaluation_start=start)
    assert_index_equal(train, labels.index[:3])
    assert_index_equal(evaluation, labels.index[5:11])
    with pytest.raises(ValueError, match="timezone awareness"):
        chronological_split(labels, evaluation_start="2026-01-10")


def test_rolling_windows_count_rows_before_purging_and_include_the_final_full_block() -> None:
    labels = _labels()
    times = pd.DatetimeIndex(labels.index)
    folds = walk_forward_splits(labels, train_size=5, evaluation_size=4)
    assert len(folds) == 2
    assert_index_equal(folds[0][0], times[:3])
    assert_index_equal(folds[0][1], times[5:7])
    assert_index_equal(folds[1][0], times[4:7])
    assert_index_equal(folds[1][1], times[9:11])
    incomplete = walk_forward_splits(labels.iloc[:-1], train_size=5, evaluation_size=4)
    assert len(incomplete) == 1


def test_expanding_windows_and_explicit_steps_preserve_declared_candidate_rows() -> None:
    labels = _labels()
    times = pd.DatetimeIndex(labels.index)
    folds = walk_forward_splits(labels, train_size=5, evaluation_size=4, step=2, expanding=True)
    assert len(folds) == 3
    for fold, expected_stop, expected_start in zip(folds, [3, 5, 7], [5, 7, 9], strict=True):
        assert_index_equal(fold[0], times[:expected_stop])
        assert_index_equal(fold[1], times[expected_start : expected_start + 2])


def test_future_appends_do_not_change_earlier_fold_membership() -> None:
    earlier = _labels(length=9)
    later = _labels(length=15)
    before = walk_forward_splits(earlier, train_size=5, evaluation_size=4)[0]
    after = walk_forward_splits(later, train_size=5, evaluation_size=4)[0]
    assert_index_equal(before[0], after[0])
    assert_index_equal(before[1], after[1])


def test_long_horizons_keep_empty_folds_and_do_not_extend_windows() -> None:
    labels = _labels(length=7, horizon=6)
    folds = walk_forward_splits(labels, train_size=3, evaluation_size=2)
    assert len(folds) == 2
    assert all(train.empty and evaluation.empty for train, evaluation in folds)
    assert walk_forward_splits(labels, train_size=6, evaluation_size=2) == []


def test_missing_rows_do_not_shift_positional_fold_boundaries() -> None:
    labels = _labels()
    times = pd.DatetimeIndex(labels.index)
    labels.loc[times[1], "forward_return"] = float("nan")
    labels.loc[times[5], "forward_return"] = float("nan")
    folds = walk_forward_splits(labels, train_size=5, evaluation_size=4)
    assert_index_equal(folds[0][0], times[[0, 2]])
    assert_index_equal(folds[0][1], times[[6]])
    assert_index_equal(folds[1][0], times[[4, 6]])


def test_all_missing_and_empty_labels_produce_empty_keys() -> None:
    labels = _labels(length=4, horizon=5)
    train, evaluation = chronological_split(labels, evaluation_start="2026-01-07")
    assert train.empty and evaluation.empty
    empty = labels.iloc[:0]
    train, evaluation = chronological_split(empty, evaluation_start="2026-01-10")
    assert train.empty and evaluation.empty
    assert walk_forward_splits(empty, train_size=1, evaluation_size=1) == []


@pytest.mark.parametrize(
    "start,end",
    [
        ("2026-01-10", "2026-01-10"),
        ("2026-01-10", "2026-01-09"),
        ("not-a-date", None),
        (pd.NaT, None),
    ],
)
def test_invalid_evaluation_boundaries_fail(start: str, end: str | None) -> None:
    with pytest.raises(ValueError, match="evaluation"):
        chronological_split(_labels(), evaluation_start=start, evaluation_end=end)


@pytest.mark.parametrize(
    "column,value", [("forward_return", float("inf")), ("label_end", pd.Timestamp("2026-01-05"))]
)
def test_invalid_outcomes_fail(column: str, value: object) -> None:
    labels = _labels()
    labels.loc[labels.index[0], column] = value
    with pytest.raises(ValueError, match="forward_return|label_end"):
        chronological_split(labels, evaluation_start="2026-01-10")


def test_timezone_mismatch_between_rows_and_endpoints_fails() -> None:
    labels = _labels()
    labels["label_end"] = labels["label_end"].dt.tz_localize("UTC")
    with pytest.raises(ValueError, match="timezone awareness"):
        chronological_split(labels, evaluation_start="2026-01-10")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"train_size": 0},
        {"evaluation_size": -1},
        {"step": True},
        {"step": 1.5},
        {"expanding": "yes"},
    ],
)
def test_invalid_fold_sizes_and_options_fail(kwargs: dict) -> None:
    options = {"train_size": 3, "evaluation_size": 2, **kwargs}
    with pytest.raises(ValueError):
        walk_forward_splits(_labels(), **options)
