"""Check the metadata and types promised for caller-owned Parquet data."""

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import pytest
from pandas.testing import assert_frame_equal

from persistra.metadata import _attach_metadata, _derived_metadata, metadata


def test_parquet_retains_dates_missing_values_and_inspectable_metadata(tmp_path: Path) -> None:
    frame = _attach_metadata(
        pd.DataFrame(
            {
                "observation_date": [date(2020, 1, 1), date(2020, 4, 1)],
                "realtime_end": [date(2020, 7, 1), date(9999, 12, 31)],
                "value": [10.0, float("nan")],
            }
        ),
        {
            "provider": "FRED",
            "dataset": "revisions",
            "series_id": "TEST",
            "retrieved_at": "2026-09-12T13:00:00+00:00",
            "units": "Index",
            "frequency": "Quarterly",
        },
    )
    path = tmp_path / "observations.parquet"
    frame.to_parquet(path, engine="pyarrow", index=False)
    restored = pd.read_parquet(path, engine="pyarrow")
    assert_frame_equal(restored, frame)
    assert metadata(restored) == metadata(frame)
    footer = pq.read_schema(path).metadata
    assert footer is not None
    assert json.loads(footer[b"PANDAS_ATTRS"])["persistra"] == metadata(frame)


def test_parquet_retains_timezone_aware_bar_labels(tmp_path: Path) -> None:
    frame = _attach_metadata(
        pd.DataFrame(
            {
                "timestamp": pd.to_datetime(["2026-01-05 09:30", "2026-07-06 09:30"]).tz_localize(
                    "America/New_York"
                ),
                "close_raw": [100.0, 101.0],
            }
        ),
        {
            "provider": "Alpha Vantage",
            "dataset": "intraday",
            "retrieved_at": "2026-09-12T13:00:00+00:00",
            "timezone": "America/New_York",
            "bar_label": "provider boundary unspecified",
        },
    )
    path = tmp_path / "bars.parquet"
    frame.to_parquet(path, engine="pyarrow", index=False)
    restored = pd.read_parquet(path, engine="pyarrow")
    assert_frame_equal(restored, frame)
    assert metadata(restored) == metadata(frame)


def test_missing_metadata_fails_explicitly() -> None:
    with pytest.raises(ValueError, match="metadata is missing"):
        metadata(pd.DataFrame({"value": [1.0]}))


def test_prepared_data_distinguishes_computation_from_source_retrieval() -> None:
    source = _attach_metadata(
        pd.DataFrame({"value": [100.0]}),
        {
            "provider": "FRED",
            "dataset": "observations",
            "series_id": "TEST",
            "retrieved_at": "2026-09-12T13:00:00+00:00",
            "units": "Index",
            "time_column": "observation_date",
        },
    )
    prepared = _derived_metadata(
        pd.DataFrame({"return": [0.1]}), "example_return", source=source, units="fractional return"
    )
    interpretation = metadata(prepared)
    assert interpretation["retrieved_at"] == metadata(source)["retrieved_at"]
    assert interpretation["series_id"] == "TEST"
    assert pd.Timestamp(interpretation["computed_at"]).tzinfo is not None
    assert interpretation["units"] == "fractional return"
    assert "time_column" not in interpretation
    assert metadata(source)["units"] == "Index"
    interpretation["series_id"] = "changed"
    assert metadata(prepared)["series_id"] == "TEST"


def test_caller_supplied_input_does_not_acquire_an_invented_provider_or_retrieval_time() -> None:
    prepared = _derived_metadata(pd.DataFrame({"value": [1.0]}), "example")
    interpretation = metadata(prepared)
    assert "computed_at" in interpretation
    assert "retrieved_at" not in interpretation
    assert "provider" not in interpretation


@pytest.mark.parametrize("field", ["retrieved_at", "computed_at"])
@pytest.mark.parametrize("value", ["2024-01-01T12:00:00", "invalid", 1, None])
def test_metadata_timestamps_must_be_valid_aware_strings(field: str, value: object) -> None:
    with pytest.raises(ValueError, match=field):
        _attach_metadata(pd.DataFrame(), {"dataset": "example", "provider": "FRED", field: value})


@pytest.mark.parametrize("value", [float("nan"), date(2020, 1, 1)])
def test_metadata_rejects_values_that_cannot_be_retained_as_json(value: object) -> None:
    frame = pd.DataFrame({"value": [1.0]})
    with pytest.raises(ValueError, match="JSON-compatible"):
        _attach_metadata(
            frame,
            {
                "provider": "FRED",
                "dataset": "observations",
                "retrieved_at": "2026-09-12T13:00:00+00:00",
                "invalid": value,
            },
        )
