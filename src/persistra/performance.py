"""Analyze supplied periodic returns without reconstructing a trading account."""

from math import isfinite, sqrt
from numbers import Real
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from persistra.labels import _numeric_values, _temporal_index
from persistra.metadata import _derived_metadata


def return_path(returns: pd.Series) -> pd.DataFrame:
    """Compound successive simple returns from an initial wealth index of one.

    Return ``wealth_index``, ``cumulative_return``, and signed ``drawdown`` on the
    source index. Each row represents a period's end. Include the initial value
    of one when finding the running peak, so a loss in the first period counts
    as drawdown. A return of -1 makes wealth zero for all subsequent periods;
    later returns do not imply recapitalization.

    Supply finite fractional returns >= -1 with a sorted, unique DatetimeIndex
    or Python date index. Reject missing values instead of skipping or filling
    them. An empty numeric series with a DatetimeIndex gives an empty path.
    Raise ValueError for malformed data, overflow, or wealth underflow to zero
    without an actual -100% return.

    The caller must supply successive, nonoverlapping returns from one wealth
    process and state whether they include dividends and costs. Forward labels
    and signal-bin means are not generally such returns. The helper does not
    infer fills, costs, positions, cash, or the return frequency.
    """
    values, _ = _returns(returns, "returns")
    result = _path(values, returns.index)
    return _derived_metadata(
        result,
        "return_path",
        source=returns,
        units={
            "wealth_index": "initial value 1",
            "cumulative_return": "fraction",
            "drawdown": "fraction",
        },
        compounding="product of one plus successive nonoverlapping simple returns",
        drawdown="wealth / running peak including initial wealth of 1 - 1",
        missing_values="rejected",
        dividends_and_costs="as represented by caller-supplied returns",
        total_loss="wealth remains zero without recapitalization",
    )


def performance_summary(
    returns: pd.Series,
    *,
    periods_per_year: float,
    risk_free: float | pd.Series,
    benchmark: pd.Series | None = None,
) -> pd.DataFrame:
    """Summarize one series of successive, nonoverlapping simple returns.

    Use the same input rules as ``return_path``. ``periods_per_year`` must be a
    positive finite number of the supplied periods per year, for example 12 for
    monthly returns or a caller-chosen number of trading sessions. Annualize by
    observation count, not elapsed calendar time. The caller must establish
    consistent period lengths; no calendar or frequency is inferred.

    ``risk_free`` is an explicit constant simple return per input period, or a
    Series of such returns on exactly the same dates. Pass 0.0 explicitly when
    desired. An annual effective rate must first be converted by the caller.
    Optional benchmark returns must cover those exact periods too. Different
    aware timezones may represent the same instants; naive and aware indices
    cannot mix. Do not intersect indices, drop missing periods, or fill returns.

    Return a one-row DataFrame with n_periods, total_return, annualized_return,
    annualized_volatility, sharpe_ratio, and max_drawdown. Total return compounds
    all periods; annualized return raises gross growth to periods_per_year / n.
    Volatility uses sample standard deviation (ddof=1) times sqrt(periods_per_year).
    Sharpe uses mean(r - risk_free) / sample_std(r - risk_free) times that root.
    These conventional risk scalings assume comparable periods and do not correct
    serial dependence. Max drawdown is signed and includes the initial baseline.

    Also return benchmark_total_return, benchmark_annualized_return,
    relative_total_return (gross growth / benchmark gross growth - 1),
    annualized_tracking_error (sample_std(r - benchmark) times the same root),
    and information_ratio (mean(r - benchmark) / that sample standard deviation
    times the root). These columns are NaN without a benchmark. Relative return
    is NaN when benchmark wealth is zero. Do not compound arithmetic differences
    as an account return.

    With no periods, all metrics are NaN and n_periods is zero. With one period,
    sample deviations and ratios are NaN. Zero variability makes a ratio NaN,
    including a constant positive excess return. Ratios are also NaN when their
    deviation is at most 4 * float64 epsilon * max(abs(period differences)); this
    guards against subtraction roundoff. Return metrics are fractions; ratios
    are unitless. Reject invalid inputs and unrepresentable calculations.
    """
    periods = _positive_number(periods_per_year, "periods_per_year")
    values, times = _returns(returns, "returns")
    if isinstance(risk_free, pd.Series):
        risk, risk_times = _returns(risk_free, "risk_free")
        _same_periods(times, risk_times, "risk_free")
        risk_description: float | str = "aligned Series of per-period simple returns"
    else:
        if isinstance(risk_free, bool) or not isinstance(risk_free, Real):
            raise ValueError("risk_free must be a per-period number or aligned Series")
        if not isfinite(risk_free) or risk_free < -1:
            raise ValueError("risk_free must be finite and at least -1")
        risk = np.full(len(values), float(risk_free), dtype=np.float64)
        risk_description = float(risk_free)
    bench: NDArray[np.float64] | None = None
    if benchmark is not None:
        bench, benchmark_times = _returns(benchmark, "benchmark")
        _same_periods(times, benchmark_times, "benchmark")

    metrics: dict[str, float] = dict.fromkeys(
        (
            "total_return",
            "annualized_return",
            "annualized_volatility",
            "sharpe_ratio",
            "max_drawdown",
            "benchmark_total_return",
            "benchmark_annualized_return",
            "relative_total_return",
            "annualized_tracking_error",
            "information_ratio",
        ),
        float("nan"),
    )
    if len(values):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                path = _path(values, returns.index)
                log_growth = _log_growth(values)[-1]
                root = sqrt(periods)
                excess = values - risk
                metrics.update(
                    total_return=float(path["cumulative_return"].iloc[-1]),
                    annualized_return=_growth(log_growth * (periods / len(values))),
                    annualized_volatility=_sample_std(values) * root,
                    sharpe_ratio=_ratio(excess, root),
                    max_drawdown=float(cast(pd.Series, path["drawdown"]).min()),
                )
                if bench is not None:
                    # Validate intermediate wealth as well as the final growth.
                    _path(bench, returns.index)
                    benchmark_growth = _log_growth(bench)[-1]
                    active = values - bench
                    metrics.update(
                        benchmark_total_return=_growth(benchmark_growth),
                        benchmark_annualized_return=_growth(
                            benchmark_growth * (periods / len(values))
                        ),
                        relative_total_return=(
                            float("nan")
                            if np.isneginf(benchmark_growth)
                            else _growth(log_growth - benchmark_growth)
                        ),
                        annualized_tracking_error=_sample_std(active) * root,
                        information_ratio=_ratio(active, root),
                    )
        except (FloatingPointError, OverflowError):
            raise ValueError("performance calculation exceeds floating-point bounds") from None
    if any(np.isinf(value) for value in metrics.values()):
        raise ValueError("performance calculation exceeds floating-point bounds")
    return _derived_metadata(
        pd.DataFrame([{"n_periods": len(values), **metrics}]),
        "performance_summary",
        source=returns,
        periods_per_year=periods,
        risk_free=risk_description,
        risk_free_convention="arithmetic difference from per-period simple returns",
        benchmark="exactly aligned per-period simple returns" if benchmark is not None else None,
        units="fractional returns and deviations; unitless ratios; n_periods is a count",
        annualization=(
            "geometric growth by observation count; sample risk scales by sqrt(periods_per_year)"
        ),
        standard_deviation_ddof=1,
        ratio_precision_floor="4 * float64 epsilon * max(abs(period differences))",
        missing_values="rejected; no index intersection or filling",
        dividends_and_costs="as represented by caller-supplied returns",
    )


def _returns(values: pd.Series, name: str) -> tuple[NDArray[np.float64], pd.DatetimeIndex]:
    if not isinstance(values, pd.Series):
        raise ValueError(f"{name} must be a pandas Series")
    times = _temporal_index(values.index)
    numeric = _numeric_values(values, name)
    if numeric.isna().any():
        raise ValueError(f"{name} must not contain missing values")
    if (numeric < -1).any():
        raise ValueError(f"{name} must contain fractional simple returns at least -1")
    return numeric.to_numpy(dtype=np.float64), times


def _same_periods(reference: pd.DatetimeIndex, other: pd.DatetimeIndex, name: str) -> None:
    if reference.tz is not None and other.tz is not None:
        reference, other = reference.tz_convert("UTC"), other.tz_convert("UTC")
    if not reference.equals(other):
        raise ValueError(f"{name} must have exactly the same index periods as returns")


def _positive_number(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _log_growth(values: NDArray[np.float64]) -> NDArray[np.float64]:
    with np.errstate(divide="ignore"):
        return np.cumsum(np.log1p(values), dtype=np.float64)


def _path(values: NDArray[np.float64], index: pd.Index) -> pd.DataFrame:
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            logs = _log_growth(values)
            wealth = np.exp(logs)
            if ((wealth == 0) & np.isfinite(logs)).any():
                raise ValueError("compounded wealth underflowed to zero without a total loss")
            peaks = np.maximum.accumulate(np.maximum(logs, 0.0))
            result = pd.DataFrame(
                {
                    "wealth_index": wealth,
                    "cumulative_return": np.expm1(logs),
                    "drawdown": np.expm1(logs - peaks),
                },
                index=index,
            )
    except (FloatingPointError, OverflowError):
        raise ValueError("compounded return path exceeds floating-point bounds") from None
    return result


def _growth(log_growth: float) -> float:
    return float(np.expm1(log_growth))


def _sample_std(values: NDArray[np.float64]) -> float:
    if len(values) < 2:
        return float("nan")
    if (values == values[0]).all():
        return 0.0
    return float(np.std(values, ddof=1, dtype=np.float64))


def _ratio(values: NDArray[np.float64], root: float) -> float:
    deviation = _sample_std(values)
    if not isfinite(deviation) or deviation == 0:
        return float("nan")
    precision_floor = 4 * np.finfo(np.float64).eps * float(np.max(np.abs(values)))
    if deviation <= precision_floor:
        return float("nan")
    return float(np.mean(values, dtype=np.float64) / deviation * root)
