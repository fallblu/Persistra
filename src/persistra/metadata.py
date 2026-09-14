"""Inspect the compact metadata carried by acquired and prepared pandas tables."""

import json
from datetime import UTC, datetime
from typing import Any

import pandas as pd


def metadata(frame: pd.DataFrame | pd.Series) -> dict[str, Any]:
    """Return a JSON-compatible copy of the table's interpretation metadata.

    Raise ValueError if metadata is missing or malformed. Call this after loading
    retained Parquet data and after transformations; review units and time meaning
    when a transformation changes the observations. This check cannot infer whether
    a caller's transformation left those meanings valid.

    Use pandas with engine="pyarrow" to save and load the table. The metadata lives
    in frame.attrs["persistra"] and the Parquet footer's PANDAS_ATTRS JSON entry.
    Acquired tables have provider and retrieved_at fields. Prepared tables have
    computed_at and retain source identity and retrieval time where supplied.
    Neither timestamp establishes historical information availability.
    """
    value = frame.attrs.get("persistra")
    if not isinstance(value, dict):
        raise ValueError(
            "Persistra metadata is missing; review the table's source and transformations"
        )
    required = ["dataset"]
    if "retrieved_at" in value:
        required.extend(["provider", "retrieved_at"])
    if "computed_at" in value:
        required.append("computed_at")
    if "retrieved_at" not in value and "computed_at" not in value:
        raise ValueError("Persistra metadata requires retrieved_at or computed_at")
    for key in required:
        if not isinstance(value.get(key), str) or not value[key]:
            raise ValueError(f"Persistra metadata requires a nonempty {key}")
    for key in ("retrieved_at", "computed_at"):
        if key in value:
            try:
                when = datetime.fromisoformat(value[key])
                if when.utcoffset() is None:
                    raise ValueError
            except ValueError:
                raise ValueError(f"Persistra {key} must include a timezone") from None
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError):
        raise ValueError("Persistra metadata must contain finite, JSON-compatible values") from None


def _attach_metadata(frame: pd.DataFrame, values: dict[str, Any]) -> pd.DataFrame:
    frame.attrs["persistra"] = values
    frame.attrs["persistra"] = metadata(frame)
    return frame


def _derived_metadata(
    frame: pd.DataFrame,
    dataset: str,
    *,
    source: pd.DataFrame | pd.Series | None = None,
    **details: Any,
) -> pd.DataFrame:
    values: dict[str, Any] = {}
    if source is not None and "persistra" in source.attrs:
        original = metadata(source)
        for key in ("provider", "symbol", "series_id", "requested_symbols", "retrieved_at"):
            if key in original:
                values[key] = original[key]
    values.update(dataset=dataset, computed_at=datetime.now(UTC).isoformat(), **details)
    frame.attrs = {}
    return _attach_metadata(frame, values)
