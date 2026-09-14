"""Describe signal relationships and observed forward outcomes with coverage."""

from collections.abc import Iterator, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd

from persistra.labels import _numeric_values, _positive_integer
from persistra.metadata import _derived_metadata

_COUNTS = {"n_rows": "int64", "n_signal": "int64", "n_pairs": "int64"}


def information_coefficients(
    data: pd.DataFrame,
    *,
    by: str | Sequence[str] | None,
    price_kind: str,
    method: str = "spearman",
    min_pairs: int = 3,
) -> pd.DataFrame:
    """Correlate each group's signal and forward return using paired observations.

    Supply a unique-indexed table with numeric ``signal`` and ``forward_return``
    columns. Values must be finite or missing; fractional returns must be >= -1.
    ``price_kind`` declares ``"split_normalized_price"`` (excluding dividends) or
    ``"total_return_index"`` (including dividends). This helper does not construct
    labels or validate their historical availability. Select evaluation rows first.

    Pass grouping column names explicitly, such as ``["decision_time", "horizon"]``
    for cross-sectional comparisons. ``by=None`` pools every row. Group values
    cannot be missing. Each horizon uses its own available pairs, without silently
    matching samples across horizons. Groups appear in input order.

    Return grouping columns plus ``ic``, ``n_rows``, ``n_signal``, ``n_pairs``, and
    ``label_coverage``. Counts include all group rows, known signals, and complete
    signal/return pairs. Coverage is n_pairs / n_signal, or NaN without any signal.
    Use pandas correlation with ``method="spearman"`` (average ranks for ties) or
    ``"pearson"``. IC is NaN for a constant paired series or fewer than ``min_pairs``
    pairs; this integer must be at least 2. Keep counts for undefined results.

    Return an empty table for empty input. Raise ValueError for malformed data,
    options, or numerical overflow. IC does not establish statistical significance,
    causal prediction, or investable performance.
    """
    if method not in ("spearman", "pearson"):
        raise ValueError("method must be 'spearman' or 'pearson'")
    min_pairs = _positive_integer(min_pairs, "min_pairs")
    if min_pairs < 2:
        raise ValueError("min_pairs must be at least 2")
    dtypes = {"ic": "float64", **_COUNTS, "label_coverage": "float64"}
    frame, keys = _prepare(data, by, price_kind, set(dtypes))
    records = []
    for identity, group in _groups(frame, keys):
        paired = group.dropna(subset=["signal", "forward_return"])
        counts = _counts(group)
        coefficient = float("nan")
        if (
            len(paired) >= min_pairs
            and paired["signal"].nunique() > 1
            and paired["forward_return"].nunique() > 1
        ):
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    coefficient = cast(pd.Series, paired["signal"]).corr(
                        cast(pd.Series, paired["forward_return"]), method=method
                    )
            except FloatingPointError:
                raise ValueError("correlation exceeds numeric bounds") from None
            if not np.isfinite(coefficient):
                raise ValueError("correlation exceeds numeric bounds")
        records.append({**identity, "ic": coefficient, **counts})
    result = _result(records, frame, keys, dtypes)
    return _derived_metadata(
        result,
        "information_coefficients",
        source=data,
        by=keys or None,
        price_kind=price_kind,
        method=method,
        min_pairs=min_pairs,
        units="dimensionless correlation",
        sample_policy="complete pairs within each group; no matching across horizons",
        label_coverage="n_pairs / n_signal; undefined with no known signal",
    )


def quantile_returns(
    data: pd.DataFrame,
    *,
    by: str | Sequence[str] | None,
    price_kind: str,
    quantiles: int = 5,
) -> pd.DataFrame:
    """Summarize observed forward returns in bins formed from all known signals.

    Accept the same table, explicit grouping, and price convention as
    ``information_coefficients``. Within each group, use pandas qcut with duplicate
    edges dropped. Form bins before excluding missing outcomes, so unavailable
    future labels cannot change bin membership. Never split signal ties by row
    order. Number occupied bins densely from 1, lowest signal first; ties or small
    samples can produce fewer than the requested positive integer ``quantiles``.
    Constant known signals form one bin, which provides no signal separation.

    Return grouping columns plus ``quantile``, ``n_rows``, ``n_signal``, ``n_pairs``,
    ``label_coverage``, ``mean_return``, ``median_return``, and ``std_return``. Counts
    and coverage have the same meaning as for IC, but within each bin. Return
    statistics use complete signal/return pairs and fractional units. Sample
    standard deviation uses ddof=1 and is NaN with fewer than two pairs. Other
    statistics are NaN without pairs.

    Missing signals appear in a final row with ``quantile=<NA>``, no pairs, and
    NaN coverage and statistics, even if their returns are known. This row keeps
    total sample coverage inspectable; it is not a signal bin. An all-missing
    signal group produces only that row. Empty input returns an empty table.

    Select evaluation rows before calling. Groups and horizons use their own
    samples. These bins describe observed labels; they do not simulate portfolios,
    costs, or turnover. Do not compound overlapping horizons as account returns.
    Raise ValueError for malformed data, options, or numerical overflow.
    """
    quantiles = _positive_integer(quantiles, "quantiles")
    dtypes = {
        "quantile": "Int64",
        **_COUNTS,
        "label_coverage": "float64",
        "mean_return": "float64",
        "median_return": "float64",
        "std_return": "float64",
    }
    frame, keys = _prepare(data, by, price_kind, set(dtypes))
    records = []
    for identity, group in _groups(frame, keys):
        signal = cast(pd.Series, group["signal"])
        bins = pd.Series(pd.NA, index=group.index, dtype="Int64")
        known = signal.dropna()
        if len(known):
            if known.nunique() == 1:
                bins.loc[known.index] = 1
            else:
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        assigned, edges = cast(
                            tuple[pd.Series, np.ndarray],
                            pd.qcut(
                                known, quantiles, labels=False, duplicates="drop", retbins=True
                            ),
                        )
                except FloatingPointError:
                    raise ValueError("signal quantile edges exceed numeric bounds") from None
                codes = pd.Series(assigned)
                if codes.isna().any() or not np.isfinite(edges).all():
                    raise ValueError("signal quantile edges exceed numeric bounds")
                bins.loc[known.index] = codes.rank(method="dense").astype("Int64")
        for quantile in sorted(bins.dropna().unique()):
            members = group.loc[bins == quantile]
            records.append({**identity, "quantile": quantile, **_bin_summary(members)})
        if bins.isna().any():
            members = group.loc[bins.isna()]
            records.append({**identity, "quantile": pd.NA, **_bin_summary(members)})
    result = _result(records, frame, keys, dtypes)
    return _derived_metadata(
        result,
        "quantile_returns",
        source=data,
        by=keys or None,
        price_kind=price_kind,
        quantiles_requested=quantiles,
        units="fractional forward return",
        binning="qcut on known signals; drop duplicate edges; number occupied bins densely",
        constant_signals="one bin; no signal separation",
        missing_signals="quantile null; retained counts but no pairs or return statistics",
        std_ddof=1,
        label_coverage="n_pairs / n_signal; undefined with no known signal",
        interpretation="observed outcomes; do not compound overlapping labels",
    )


def _prepare(
    data: pd.DataFrame,
    by: str | Sequence[str] | None,
    price_kind: str,
    output_columns: set[str],
) -> tuple[pd.DataFrame, list[str]]:
    if not data.index.is_unique:
        raise ValueError("data index must be unique")
    if not data.columns.is_unique or not {"signal", "forward_return"}.issubset(data):
        raise ValueError("data needs unique columns including signal and forward_return")
    if price_kind not in ("split_normalized_price", "total_return_index"):
        raise ValueError("price_kind must be 'split_normalized_price' or 'total_return_index'")
    if by is None:
        keys = []
    elif isinstance(by, str):
        keys = [by]
    elif isinstance(by, Sequence):
        keys = list(by)
        if not keys:
            raise ValueError("by must name grouping columns or be explicitly None")
    else:
        raise ValueError("by must name grouping columns or be explicitly None")
    if any(not isinstance(key, str) or not key for key in keys) or len(set(keys)) != len(keys):
        raise ValueError("by must contain distinct nonempty column names")
    if set(keys) & ({"signal", "forward_return"} | output_columns):
        raise ValueError(
            "grouping columns must differ from signal, forward_return, and output columns"
        )
    if missing := set(keys) - set(data.columns):
        raise ValueError(f"grouping columns are missing: {sorted(missing)}")
    frame = (
        cast(pd.DataFrame, data[[*keys, "signal", "forward_return"]]).copy().reset_index(drop=True)
    )
    if any(cast(pd.Series, frame[key]).isna().any() for key in keys):
        raise ValueError("grouping columns cannot contain missing values")
    for column in ("signal", "forward_return"):
        values = cast(pd.Series, frame[column])
        frame[column] = (
            _numeric_values(values, column)
            if values.notna().any()
            else pd.Series(float("nan"), index=frame.index)
        )
    if (frame["forward_return"] < -1.0).any():
        raise ValueError("forward_return must be fractional price or total-index returns >= -1")
    return frame, keys


def _groups(data: pd.DataFrame, keys: list[str]) -> Iterator[tuple[dict[str, Any], pd.DataFrame]]:
    if not len(data):
        return
    if not keys:
        yield {}, data
        return
    for values, group in data.groupby(keys, sort=False, observed=True, dropna=False):
        identity = values if isinstance(values, tuple) else (values,)
        yield dict(zip(keys, identity, strict=True)), group


def _counts(group: pd.DataFrame) -> dict[str, int | float]:
    n_signal = len(group["signal"].dropna())
    n_pairs = len(group.dropna(subset=["signal", "forward_return"]))
    return {
        "n_rows": len(group),
        "n_signal": n_signal,
        "n_pairs": n_pairs,
        "label_coverage": n_pairs / n_signal if n_signal else float("nan"),
    }


def _bin_summary(group: pd.DataFrame) -> dict[str, int | float]:
    paired = group.dropna(subset=["signal", "forward_return"])
    returns = cast(pd.Series, paired["forward_return"])
    mean = median = deviation = float("nan")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if len(returns):
                mean = float(returns.mean())
                median = float(returns.median())
            if len(returns) >= 2:
                deviation = (
                    0.0 if returns.nunique() == 1 else float(cast(float, returns.std(ddof=1)))
                )
    except FloatingPointError:
        raise ValueError("return summary exceeds numeric bounds") from None
    if len(returns) and not np.isfinite([mean, median]).all():
        raise ValueError("return summary exceeds numeric bounds")
    if len(returns) >= 2 and not np.isfinite(deviation):
        raise ValueError("return summary exceeds numeric bounds")
    return {
        **_counts(group),
        "mean_return": mean,
        "median_return": median,
        "std_return": deviation,
    }


def _result(
    records: list[dict[str, Any]], data: pd.DataFrame, keys: list[str], dtypes: dict[str, str]
) -> pd.DataFrame:
    result = pd.DataFrame(records, columns=[*keys, *dtypes]).astype(dtypes)
    for key in keys:
        result[key] = result[key].astype(data[key].dtype)
    return result
