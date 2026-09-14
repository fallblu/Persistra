"""Check horizon meaning, retained coverage, and explicit price conventions."""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal

from persistra.labels import forward_returns
from persistra.metadata import metadata


def test_horizon_counts_rows_without_filling_intermediate_or_endpoint_prices() -> None:
    times = pd.DatetimeIndex(["2026-01-05", "2026-01-07", "2026-01-08", "2026-01-12"])
    prices = pd.Series([100.0, float("nan"), 110.0, 121.0], index=times)
    result = forward_returns(prices, horizon=2, price_kind="split_normalized_price")
    assert_series_equal(
        result["forward_return"],
        pd.Series(
            [0.1, float("nan"), float("nan"), float("nan")], index=times, name="forward_return"
        ),
    )
    assert_series_equal(
        result["label_end"],
        pd.Series([times[2], times[3], pd.NaT, pd.NaT], index=times, name="label_end"),
    )
    one_row = forward_returns(prices, horizon=1, price_kind="split_normalized_price")
    assert one_row["forward_return"].isna().tolist() == [True, True, False, True]
    assert one_row["label_end"].iloc[0] == times[1]
    assert one_row["forward_return"].iloc[2] == pytest.approx(0.1)


@pytest.mark.parametrize("price_kind", ["split_normalized_price", "total_return_index"])
def test_price_convention_is_explicit_and_source_is_unchanged(price_kind: str) -> None:
    prices = pd.Series([50.0, 55.0], index=pd.date_range("2026-01-05", periods=2))
    original = prices.copy(deep=True)
    result = forward_returns(prices, horizon=1, price_kind=price_kind)
    assert result["forward_return"].iloc[0] == pytest.approx(0.1)
    assert metadata(result)["price_kind"] == price_kind
    assert metadata(result)["horizon"] == 1
    assert metadata(result)["units"] == "fractional return"
    assert_series_equal(prices, original)


def test_date_index_is_preserved_and_endpoints_are_calendar_labels() -> None:
    dates = pd.Index([date(2026, 1, 5), date(2026, 1, 9)], name="date")
    result = forward_returns(
        pd.Series([100.0, 90.0], index=dates), horizon=1, price_kind="split_normalized_price"
    )
    assert_index_equal(result.index, dates)
    assert result["label_end"].iloc[0] == pd.Timestamp("2026-01-09")
    assert result["label_end"].dt.tz is None
    assert result["forward_return"].iloc[0] == pytest.approx(-0.1)


def test_timezone_aware_endpoints_and_metadata_survive_parquet(tmp_path: Path) -> None:
    times = pd.DatetimeIndex(["2026-03-06 16:00", "2026-03-09 16:00"], tz="America/New_York")
    result = forward_returns(
        pd.Series([100.0, 110.0], index=times), horizon=1, price_kind="total_return_index"
    )
    assert result["label_end"].iloc[0] == times[1]
    path = tmp_path / "labels.parquet"
    result.to_parquet(path, engine="pyarrow")
    restored = pd.read_parquet(path, engine="pyarrow")
    assert_frame_equal(restored, result)
    assert metadata(restored) == metadata(result)


def test_nullable_prices_and_horizon_beyond_history_retain_missing_labels() -> None:
    prices = pd.Series(
        [100.0, pd.NA, 121.0], dtype="Float64", index=pd.date_range("2026-01-05", periods=3)
    )
    result = forward_returns(prices, horizon=2, price_kind="split_normalized_price")
    assert result["forward_return"].iloc[0] == pytest.approx(0.21)
    unavailable = forward_returns(prices, horizon=4, price_kind="split_normalized_price")
    assert len(unavailable) == len(prices)
    assert unavailable.isna().all().all()
    empty = forward_returns(prices.iloc[:0], horizon=1, price_kind="split_normalized_price")
    assert empty.empty
    assert_index_equal(empty.index, pd.DatetimeIndex(prices.index)[:0])


@pytest.mark.parametrize(
    "prices",
    [[0.0, 1.0], [-1.0, 1.0], [float("inf"), 1.0], [True, False], ["100", "101"], [1j, 2j]],
)
def test_invalid_price_levels_fail(prices: list) -> None:
    with pytest.raises(ValueError, match="prices"):
        forward_returns(
            pd.Series(prices, index=pd.date_range("2026-01-05", periods=2)),
            horizon=1,
            price_kind="split_normalized_price",
        )


@pytest.mark.parametrize("horizon", [0, -1, True, 1.5])
def test_horizon_must_be_a_positive_integer(horizon: int) -> None:
    with pytest.raises(ValueError, match="horizon"):
        forward_returns(
            pd.Series([100.0], index=pd.date_range("2026-01-05", periods=1)),
            horizon=horizon,
            price_kind="split_normalized_price",
        )


def test_raw_and_unspecified_adjusted_prices_are_not_accepted_conventions() -> None:
    prices = pd.Series([100.0], index=pd.date_range("2026-01-05", periods=1))
    with pytest.raises(ValueError, match="price_kind"):
        forward_returns(prices, horizon=1, price_kind="adjusted")


@pytest.mark.parametrize(
    "index",
    [
        pd.Index([1, 2]),
        pd.Index(["2026-01-05", "2026-01-06"]),
        pd.DatetimeIndex(["2026-01-06", "2026-01-05"]),
        pd.DatetimeIndex(["2026-01-05", "2026-01-05"]),
        pd.DatetimeIndex(["2026-01-05", pd.NaT]),
    ],
)
def test_ambiguous_or_invalid_indices_fail(index: pd.Index) -> None:
    with pytest.raises(ValueError, match="index"):
        forward_returns(
            pd.Series([100.0, 110.0], index=index), horizon=1, price_kind="split_normalized_price"
        )
