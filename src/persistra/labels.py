"""Forward outcomes with explicit price conventions and horizon endpoints."""

from datetime import date
from math import isfinite
from numbers import Integral

import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype, is_numeric_dtype

from persistra.metadata import _derived_metadata


def forward_returns(prices: pd.Series, *, horizon: int, price_kind: str) -> pd.DataFrame:
    """Return fractional forward returns and their ``label_end`` timestamps.

    Compute ``prices.iloc[i + horizon] / prices.iloc[i] - 1``. ``horizon`` is
    a positive integer number of input rows, not calendar or trading sessions.
    Keep every input row. A missing base or endpoint price gives a missing return;
    its endpoint remains known. An endpoint beyond the input gives NaN and NaT.
    Intermediate missing prices do not invalidate a return with known endpoints.

    Supply positive finite numeric prices or missing values on a sorted, unique
    DatetimeIndex or an index of Python dates. Preserve the input index; date
    endpoints become naive timestamps. Naive timestamps are calendar or period
    labels and never establish information availability.

    ``price_kind`` must be ``"split_normalized_price"`` or ``"total_return_index"``.
    The former excludes dividend income; the latter includes it as represented by
    the caller's index. The caller must supply coherent share units or a total
    return index. This function neither adjusts prices nor fills missing values.
    It cannot establish whether a price history was available at a past decision.
    Overlapping horizons are evaluation outcomes, not successive account returns.

    Raise ValueError for invalid indices, prices, horizons, or conventions.
    """
    horizon = _positive_integer(horizon, "horizon")
    if price_kind not in ("split_normalized_price", "total_return_index"):
        raise ValueError("price_kind must be 'split_normalized_price' or 'total_return_index'")
    times = _temporal_index(prices.index)
    levels = _numeric_values(prices, "prices")
    if (levels.dropna() <= 0).any():
        raise ValueError("prices must be positive finite numbers or missing")
    returns = levels.shift(-horizon) / levels - 1.0
    if not returns.dropna().map(isfinite).all():
        raise ValueError("price ratios must produce finite forward returns")
    frame = pd.DataFrame(
        {
            "forward_return": returns,
            "label_end": pd.Series(times, index=prices.index).shift(-horizon),
        },
        index=prices.index,
    )
    return _derived_metadata(
        frame,
        "forward_returns",
        source=prices,
        horizon=horizon,
        horizon_units="input rows",
        price_kind=price_kind,
        units="fractional return",
        time_semantics="input labels and forward endpoints; not information availability",
    )


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _temporal_index(index: pd.Index) -> pd.DatetimeIndex:
    if isinstance(index, pd.DatetimeIndex):
        times = index
    elif len(index) and all(isinstance(value, date) for value in index):
        try:
            times = pd.DatetimeIndex(index)
        except (TypeError, ValueError):
            raise ValueError("index must contain consistent dates or timestamps") from None
    else:
        raise ValueError("index must be a DatetimeIndex or contain Python dates")
    if times.hasnans or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError("index must be sorted, unique, and contain no missing timestamps")
    return times


def _numeric_values(values: pd.Series, name: str) -> pd.Series:
    if (
        not is_numeric_dtype(values.dtype)
        or is_bool_dtype(values.dtype)
        or is_complex_dtype(values.dtype)
    ):
        raise ValueError(f"{name} must have a real numeric dtype")
    result = values.astype("float64")
    if not result.dropna().map(isfinite).all():
        raise ValueError(f"{name} must contain finite numbers or missing values")
    return result
