"""Align one timestamped value series to decisions using known availability."""

from collections.abc import Sequence
from datetime import datetime, timedelta
from math import isfinite
from typing import cast

import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype

from persistra.metadata import _derived_metadata, metadata


def align_available(
    observations: pd.DataFrame,
    decision_times: pd.Index | pd.Series | Sequence[datetime | str],
    *,
    publication_lag: timedelta | str,
    max_staleness: timedelta | str | None,
) -> pd.DataFrame:
    """Select the latest known economic observation for each decision.

    Supply one value series with ``observation_time``, ``available_at``, and
    ``value`` columns. Economic times and decisions must be aware timestamps.
    Availability must be aware or missing; unknown availability excludes the row.
    ``publication_lag`` is an explicit nonnegative elapsed duration added to
    availability. A row is eligible only when both its economic time and this
    delayed availability are at or before the decision. Output uses UTC.

    Among eligible rows, choose the newest economic time, then its most recently
    available revision. A late revision of an older observation cannot displace
    a newer observation. Missing values remain missing instead of falling back
    to older nonmissing values. Duplicate economic-time/availability pairs are
    ambiguous and raise ValueError. Input observations may be unordered.

    ``max_staleness`` limits elapsed age from economic time, not from revision or
    retrieval time. Equality is allowed. Pass None explicitly for no age limit.
    Mask a stale value but retain its selected times, ``age``, and ``stale`` flag.
    Decisions must be unique and increasing. Return one row per decision indexed
    by ``decision_time``; unmatched rows have NaN/NaT and ``stale=False``.

    This helper carries known values forward within the stated age limit. It
    does not infer availability, fill source gaps, or expire vintage intervals.
    Use ``persistra.vintages.select_vintages`` for FRED revision intervals;
    economic period dates do not identify exact observation instants.
    """
    required = {"observation_time", "available_at", "value"}
    if not observations.columns.is_unique or not required.issubset(observations):
        raise ValueError(
            "observations need unique observation_time, available_at, and value columns"
        )
    lag = _duration(publication_lag, "publication_lag")
    limit = None if max_staleness is None else _duration(max_staleness, "max_staleness")
    economic = _times(cast(pd.Series, observations["observation_time"]), "observation_time")
    available = _times(
        cast(pd.Series, observations["available_at"]), "available_at", allow_missing=True
    )
    decisions = _times(decision_times, "decision_times")
    if not decisions.is_unique or not decisions.is_monotonic_increasing:
        raise ValueError("decision_times must be unique and increasing")
    values = cast(pd.Series, observations["value"])
    if len(values) and (
        not is_numeric_dtype(values.dtype)
        or is_bool_dtype(values.dtype)
        or is_complex_dtype(values.dtype)
    ):
        raise ValueError("value must have a real numeric dtype")
    values = values.astype("float64")
    if not values.dropna().map(isfinite).all():
        raise ValueError("value must contain finite numbers or missing values")
    try:
        usable = available + lag
    except (ValueError, OverflowError):
        raise ValueError("publication_lag exceeds supported timestamp bounds") from None
    rows = pd.DataFrame(
        {
            "observation_time": economic,
            "available_at": available,
            "usable_at": usable,
            "value": values.to_numpy(),
        }
    )
    rows = rows.loc[rows["available_at"].notna()].copy()
    if rows.duplicated(["observation_time", "available_at"]).any():
        raise ValueError("observation_time and available_at pairs must be unique")
    # Eligibility also excludes a future economic timestamp announced in advance.
    rows["eligible_at"] = rows[["observation_time", "usable_at"]].max(axis=1)
    rows = rows.sort_values(["eligible_at", "observation_time", "available_at"])

    # Retain only changes to the newest observation/revision known so far.
    # This avoids a decision-by-observation cross product and economic-time regressions.
    frontier: list[int] = []
    latest: tuple[pd.Timestamp, pd.Timestamp] | None = None
    for row in rows.itertuples():
        key = (row.observation_time, row.available_at)
        if latest is None or key > latest:
            frontier.append(row.Index)
            latest = key
    events = rows.loc[frontier].drop_duplicates("eligible_at", keep="last")
    result = pd.merge_asof(
        pd.DataFrame({"decision_time": decisions}),
        events,
        left_on="decision_time",
        right_on="eligible_at",
        direction="backward",
    ).drop(columns="eligible_at")
    result = result.set_index("decision_time")
    result["age"] = result.index - result["observation_time"]
    result["stale"] = False if limit is None else result["age"] > limit
    result.loc[result["stale"], "value"] = float("nan")
    source = metadata(observations) if "persistra" in observations.attrs else {}
    return _derived_metadata(
        result,
        "aligned_available",
        source=observations,
        publication_lag=str(lag),
        max_staleness=None if limit is None else str(limit),
        staleness_clock="elapsed time since observation_time",
        selection="newest eligible observation_time, then latest available_at",
        timezone="UTC",
        units=source.get("units", "unspecified"),
        **{key: source[key] for key in ("currency", "frequency") if key in source},
    )


def _duration(value: timedelta | str, name: str) -> pd.Timedelta:
    if not isinstance(value, timedelta | str):
        raise ValueError(f"{name} must be an explicit nonnegative duration")
    try:
        duration = pd.Timedelta(value)
        if pd.isna(duration) or duration < pd.Timedelta(0):
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be an explicit nonnegative duration") from None
    return cast(pd.Timedelta, duration)


def _times(
    values: pd.Index | pd.Series | Sequence[datetime | str],
    name: str,
    *,
    allow_missing: bool = False,
) -> pd.DatetimeIndex:
    if isinstance(values, str | bytes):
        raise ValueError(f"{name} must be a sequence of timezone-aware timestamps")
    parsed = []
    for value in values:
        if allow_missing and pd.isna(value):
            parsed.append(pd.NaT)
            continue
        if not isinstance(value, datetime | str):
            raise ValueError(f"{name} must contain timezone-aware timestamps")
        try:
            stamp = pd.Timestamp(value)
            if pd.isna(stamp) or stamp.tzinfo is None:
                raise ValueError
            parsed.append(stamp.tz_convert("UTC"))
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{name} must contain timezone-aware timestamps") from None
    return pd.DatetimeIndex(parsed, tz="UTC").as_unit("ns")
