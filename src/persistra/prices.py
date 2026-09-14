"""Prepare causal research prices while retaining raw source fields."""

from collections.abc import Sequence
from datetime import datetime, timedelta
from math import isfinite
from typing import cast

import pandas as pd

from persistra.metadata import _derived_metadata, metadata


def split_normalize(
    history: pd.DataFrame,
    splits: pd.DataFrame,
    *,
    decision_time: datetime | str,
    price_columns: Sequence[str] = ("open_raw", "high_raw", "low_raw", "close_raw"),
    volume_column: str | None = "volume_raw",
) -> pd.DataFrame:
    """Express a raw research window in the decision time's share units.

    Supply one instrument's history with unique, increasing ``timestamp`` labels
    and an explicit ``available_at`` for each row. Both columns, ``decision_time``,
    and the events' ``effective_at`` and ``available_at`` must contain aware
    datetimes or aware ISO timestamp strings. Output timestamps use UTC. A bar
    label, an event's effective date, or retrieval time alone does not establish
    historical availability; the caller must supply that interpretation.

    Keep only history with both timestamps at or before the decision. Apply only
    splits effective and available by then. ``split_factor`` means new shares per
    old share. For each history row, multiply the eligible factors strictly after
    its timestamp. Divide its prices by that product and multiply its share volume
    by it. A row exactly at an event's effective time already uses the new units.

    Return a copy retaining raw columns and the source index. Add
    ``{column}_split_normalized`` for each selected price and optional volume, plus
    ``split_factor_applied``. Select raw prices explicitly when using custom column
    names. Provider-adjusted prices are not raw inputs. Missing prices and volume
    remain missing. These prices exclude dividend income and do not implement
    corporate-action accounting. Retain the raw history and events separately.

    Raise ValueError for missing or conflicting columns, ambiguous timestamps,
    duplicate effective times, nonpositive prices or factors, negative volume,
    nonfinite values, or numeric overflow. Missing factors are invalid. An empty
    history or event table is valid when it has the required columns.
    """
    if isinstance(price_columns, str) or not price_columns:
        raise ValueError("price_columns must be a nonempty sequence of column names")
    selected = list(price_columns)
    if any(not isinstance(column, str) or not column for column in selected):
        raise ValueError("price_columns must contain nonempty column names")
    if len(set(selected)) != len(selected):
        raise ValueError("price_columns must be distinct")
    if volume_column is not None:
        if not isinstance(volume_column, str) or not volume_column:
            raise ValueError("volume_column must be a nonempty column name or None")
        if volume_column in selected:
            raise ValueError("volume_column must differ from price_columns")
        selected.append(volume_column)
    if set(selected) & {"timestamp", "available_at", "split_factor_applied"}:
        raise ValueError("price and volume columns must differ from time and factor columns")
    for frame, required, name in (
        (history, ["timestamp", "available_at", *selected], "history"),
        (splits, ["effective_at", "available_at", "split_factor"], "splits"),
    ):
        if not frame.columns.is_unique:
            raise ValueError(f"{name} columns must be unique")
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
    output_columns = {f"{column}_split_normalized" for column in selected}
    output_columns.add("split_factor_applied")
    if output_columns & set(history.columns):
        raise ValueError("history already contains split-normalization output columns")

    decision = _timestamp(decision_time, "decision_time")
    timestamps = _times(pd.Series(history["timestamp"]), "history timestamp")
    available = _times(pd.Series(history["available_at"]), "history available_at")
    effective = _times(pd.Series(splits["effective_at"]), "splits effective_at")
    event_available = _times(pd.Series(splits["available_at"]), "splits available_at")
    if not timestamps.is_unique or not timestamps.is_monotonic_increasing:
        raise ValueError("history timestamp must be unique and increasing")
    if not effective.is_unique:
        raise ValueError("splits effective_at must be unique")
    factors = _numbers(pd.Series(splits["split_factor"]), "split_factor", allow_missing=False)
    if (factors <= 0).any():
        raise ValueError("split_factor must be positive")
    values = {column: _numbers(pd.Series(history[column]), column) for column in selected}
    for column, numeric in values.items():
        if column == volume_column:
            if (numeric < 0).any():
                raise ValueError(f"{column} must be nonnegative")
        elif (numeric <= 0).any():
            raise ValueError(f"{column} must be positive")

    visible = (timestamps <= decision) & (available <= decision)
    result = history.loc[visible].copy()
    result["timestamp"] = timestamps.loc[visible]
    result["available_at"] = available.loc[visible]
    applied = pd.Series(1.0, index=result.index)
    eligible = (effective <= decision) & (event_available <= decision)
    for effective_at, factor in zip(effective.loc[eligible], factors.loc[eligible], strict=True):
        prior = result["timestamp"] < effective_at
        applied.loc[prior] *= factor
    if not all(isfinite(value) and value > 0 for value in applied):
        raise ValueError("applied split factors overflowed or underflowed")
    result["split_factor_applied"] = applied
    for column, numeric in values.items():
        if column == volume_column:
            normalized = numeric.loc[visible] * applied
        else:
            normalized = numeric.loc[visible] / applied
        if not all(isfinite(value) for value in normalized.dropna()):
            raise ValueError(f"split normalization overflowed for {column}")
        result[f"{column}_split_normalized"] = normalized
    source = metadata(history) if "persistra" in history.attrs else {}
    return _derived_metadata(
        result,
        "split_normalized",
        source=history,
        decision_time=decision.isoformat(),
        price_columns=list(price_columns),
        volume_column=volume_column,
        factor_convention="new shares per old share",
        normalization="divide prior raw prices; multiply prior share volume",
        share_units="decision-time shares from supplied eligible split events",
        normalized_price_units="source quote currency per decision-time share",
        normalized_volume_units="decision-time shares" if volume_column is not None else None,
        currency=source.get("currency", "unspecified"),
        timezone="UTC",
        time_semantics="caller-supplied economic timestamps and historical availability",
        dividends="excluded",
        **{key: source[key] for key in ("frequency", "session", "bar_label") if key in source},
    )


def _timestamp(value: object, name: str) -> pd.Timestamp:
    if not isinstance(value, datetime | str):
        raise ValueError(f"{name} must contain timezone-aware timestamps")
    try:
        timestamp = pd.Timestamp(value)
        if pd.isna(timestamp) or timestamp.tzinfo is None:
            raise ValueError
        return cast(pd.Timestamp, timestamp.tz_convert("UTC"))
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must contain timezone-aware timestamps") from None


def _times(values: pd.Series, name: str) -> pd.Series:
    return pd.Series(
        pd.to_datetime([_timestamp(value, name) for value in values], utc=True),
        index=values.index,
    )


def _numbers(values: pd.Series, name: str, *, allow_missing: bool = True) -> pd.Series:
    try:
        if values.map(lambda value: isinstance(value, bool | complex | datetime | timedelta)).any():
            raise ValueError
        numeric = pd.Series(
            pd.to_numeric(values, errors="raise"), index=values.index, dtype="float64"
        )
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must contain real numeric values") from None
    if not allow_missing and numeric.isna().any():
        raise ValueError(f"{name} must not contain missing values")
    if not all(isfinite(value) for value in numeric.dropna()):
        raise ValueError(f"{name} must contain finite values")
    return numeric
