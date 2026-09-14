"""Chronological evaluation that excludes unavailable and crossing outcomes."""

from datetime import date
from typing import cast

import pandas as pd

from persistra.labels import _numeric_values, _positive_integer, _temporal_index


def chronological_split(
    labels: pd.DataFrame,
    *,
    evaluation_start: str | date | pd.Timestamp,
    evaluation_end: str | date | pd.Timestamp | None = None,
) -> tuple[pd.Index, pd.Index]:
    """Return training and evaluation row keys from a forward-label table.

    ``labels`` needs ``forward_return`` and ``label_end`` columns and a sorted,
    unique DatetimeIndex or index of Python dates. All known endpoints must be
    later than their row labels. Exclude rows with a missing return or endpoint.
    Training rows precede ``evaluation_start`` and their endpoints must be strictly
    earlier than it. Purge endpoint equality as well as crossing outcomes.

    Evaluation rows start at ``evaluation_start`` inclusively. When supplied,
    ``evaluation_end`` is exclusive for both row labels and outcome endpoints.
    Without it, include all remaining usable outcomes. Boundaries must match the
    index's timezone awareness; aware boundaries may use another timezone.
    Naive labels and boundaries do not establish information availability.

    Return original index keys, possibly empty. Keep the source table intact so
    the caller can report missing-label coverage. Raise ValueError for malformed
    labels or boundaries. This function does not fit models or simulate returns.
    """
    times, endpoints, usable = _label_data(labels)
    start = _boundary(evaluation_start, times, "evaluation_start")
    train = (times < start) & (endpoints < start) & usable
    evaluation = (times >= start) & usable
    if evaluation_end is not None:
        end = _boundary(evaluation_end, times, "evaluation_end")
        if end <= start:
            raise ValueError("evaluation_end must be later than evaluation_start")
        evaluation &= (times < end) & (endpoints < end)
    return labels.index[train], labels.index[evaluation]


def walk_forward_splits(
    labels: pd.DataFrame,
    *,
    train_size: int,
    evaluation_size: int,
    step: int | None = None,
    expanding: bool = False,
) -> list[tuple[pd.Index, pd.Index]]:
    """Return chronological folds measured in input rows before any exclusion.

    The first evaluation block follows ``train_size`` rows and contains
    ``evaluation_size`` rows. Advance its start by ``step`` rows; the default is
    ``evaluation_size``, giving nonoverlapping blocks. Return only full blocks.
    Use the immediately preceding ``train_size`` rows for each training window,
    or all preceding rows when ``expanding=True``.

    Exclude missing returns and endpoints. Keep training endpoints strictly before
    the evaluation block's first timestamp. Keep evaluation endpoints at or before
    that block's last timestamp, including the final block in the data. Never
    replace purged rows by extending a window. A fold can have empty training or
    evaluation keys, especially when its block is shorter than the label horizon.

    Accept the same label table as ``chronological_split``. Return original index
    keys and leave the source table available for coverage counts. Sizes and step
    must be positive integers. Raise ValueError for malformed arguments or labels.
    """
    train_size = _positive_integer(train_size, "train_size")
    evaluation_size = _positive_integer(evaluation_size, "evaluation_size")
    step = evaluation_size if step is None else _positive_integer(step, "step")
    if not isinstance(expanding, bool):
        raise ValueError("expanding must be a boolean")
    times, endpoints, usable = _label_data(labels)
    folds = []
    for start in range(train_size, len(labels) - evaluation_size + 1, step):
        stop = start + evaluation_size
        train_start = 0 if expanding else start - train_size
        train_mask = usable.iloc[train_start:start] & (endpoints[train_start:start] < times[start])
        evaluation_mask = usable.iloc[start:stop] & (endpoints[start:stop] <= times[stop - 1])
        folds.append(
            (
                labels.index[train_start:start][train_mask],
                labels.index[start:stop][evaluation_mask],
            )
        )
    return folds


def _label_data(labels: pd.DataFrame) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex, pd.Series]:
    if not labels.columns.is_unique or not {"forward_return", "label_end"}.issubset(labels):
        raise ValueError("labels need unique columns including forward_return and label_end")
    times = _temporal_index(labels.index)
    returns = _numeric_values(cast(pd.Series, labels["forward_return"]), "forward_return")
    values = cast(pd.Series, labels["label_end"])
    if not all(isinstance(value, date) for value in values.dropna()):
        raise ValueError("label_end must contain dates or timestamps, or missing values")
    try:
        endpoints = pd.DatetimeIndex(pd.to_datetime(values))
    except (TypeError, ValueError):
        raise ValueError("label_end must contain consistent dates or timestamps") from None
    if values.notna().any():
        if (times.tz is None) != (endpoints.tz is None):
            raise ValueError("label_end must match the index's timezone awareness")
        if times.tz is not None:
            endpoints = endpoints.tz_convert(times.tz)
    else:
        endpoints = pd.DatetimeIndex([pd.NaT] * len(labels), tz=times.tz)
    if (endpoints <= times).any():
        raise ValueError("each known label_end must be later than its row timestamp")
    return times, endpoints, returns.notna() & endpoints.notna()


def _boundary(value: str | date | pd.Timestamp, times: pd.DatetimeIndex, name: str) -> pd.Timestamp:
    if not isinstance(value, (str, date)):
        raise ValueError(f"{name} must be a date or timestamp")
    try:
        boundary = pd.Timestamp(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a date or timestamp") from None
    if pd.isna(boundary) or (times.tz is None) != (boundary.tz is None):
        raise ValueError(f"{name} must be nonmissing and match the index's timezone awareness")
    return cast(pd.Timestamp, boundary if times.tz is None else boundary.tz_convert(times.tz))
