"""Check supplied-return compounding, risk conventions, and sample alignment."""

from datetime import date
from math import sqrt
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_index_equal, assert_series_equal

from persistra.metadata import metadata
from persistra.performance import performance_summary, return_path


def _returns(values: list) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2024-01-02", periods=len(values)), name="returns")


def test_ten_percent_gain_then_loss_compounds_to_minus_one_percent() -> None:
    returns = _returns([0.1, -0.1])
    original = returns.copy(deep=True)
    path = return_path(returns)
    assert_index_equal(path.index, returns.index)
    assert path["wealth_index"].tolist() == pytest.approx([1.1, 0.99])
    assert path["cumulative_return"].tolist() == pytest.approx([0.1, -0.01])
    assert path["drawdown"].tolist() == pytest.approx([0.0, -0.1])

    summary = performance_summary(returns, periods_per_year=2, risk_free=0.0).iloc[0]
    assert summary["n_periods"] == 2
    assert summary["total_return"] == pytest.approx(-0.01)
    assert summary["annualized_return"] == pytest.approx(-0.01)
    assert summary["annualized_volatility"] == pytest.approx(0.2)
    assert summary["sharpe_ratio"] == pytest.approx(0.0)
    assert summary["max_drawdown"] == pytest.approx(-0.1)
    assert (
        summary[
            [
                "benchmark_total_return",
                "benchmark_annualized_return",
                "relative_total_return",
                "annualized_tracking_error",
                "information_ratio",
            ]
        ]
        .isna()
        .all()
    )
    assert_series_equal(returns, original)


def test_first_period_loss_draws_down_from_initial_wealth_one() -> None:
    returns = _returns([-0.1, 0.1])
    path = return_path(returns)
    assert path["wealth_index"].tolist() == pytest.approx([0.9, 0.99])
    assert path["drawdown"].tolist() == pytest.approx([-0.1, -0.01])
    summary = performance_summary(returns, periods_per_year=2, risk_free=0.0).iloc[0]
    assert summary["max_drawdown"] == pytest.approx(-0.1)


def test_drawdown_recovers_only_after_the_previous_wealth_peak() -> None:
    path = return_path(_returns([0.25, -0.2, 0.25, 0.2]))
    assert path["wealth_index"].tolist() == pytest.approx([1.25, 1.0, 1.25, 1.5])
    assert path["drawdown"].tolist() == pytest.approx([0.0, -0.2, 0.0, 0.0])


def test_explicit_frequency_controls_annualization_without_inferring_date_spacing() -> None:
    returns = pd.Series([0.1, -0.1], index=pd.DatetimeIndex(["2020-01-02", "2024-01-02"]))
    summary = performance_summary(returns, periods_per_year=4, risk_free=0.0).iloc[0]
    assert summary["total_return"] == pytest.approx(-0.01)
    assert summary["annualized_return"] == pytest.approx(-0.0199)
    assert summary["annualized_volatility"] == pytest.approx(0.2 * sqrt(2))


def test_constant_risk_free_is_a_per_period_fractional_return() -> None:
    summary = performance_summary(_returns([0.1, 0.3]), periods_per_year=2, risk_free=0.1).iloc[0]
    assert summary["total_return"] == pytest.approx(0.43)
    assert summary["annualized_volatility"] == pytest.approx(0.2)
    assert summary["sharpe_ratio"] == pytest.approx(1.0)


def test_varying_risk_free_uses_the_sample_deviation_of_excess_returns() -> None:
    returns = _returns([0.1, 0.2, 0.3])
    risk_free = pd.Series([0.0, 0.1, 0.1], index=returns.index)
    original = risk_free.copy(deep=True)
    summary = performance_summary(returns, periods_per_year=3, risk_free=risk_free).iloc[0]
    # Excess returns are 0.1, 0.1, 0.2: mean 2/15 and sample deviation 1/sqrt(300).
    assert summary["sharpe_ratio"] == pytest.approx(4.0)
    assert summary["annualized_volatility"] == pytest.approx(0.1 * sqrt(3))
    assert_series_equal(risk_free, original)


def test_benchmark_relative_wealth_and_active_return_risk_have_distinct_meanings() -> None:
    returns = _returns([0.1, -0.1])
    benchmark = pd.Series([0.05, 0.0], index=returns.index)
    original = benchmark.copy(deep=True)
    summary = performance_summary(
        returns, periods_per_year=2, risk_free=0.0, benchmark=benchmark
    ).iloc[0]
    assert summary["benchmark_total_return"] == pytest.approx(0.05)
    assert summary["benchmark_annualized_return"] == pytest.approx(0.05)
    assert summary["relative_total_return"] == pytest.approx(-2 / 35)
    assert summary["annualized_tracking_error"] == pytest.approx(0.15)
    assert summary["information_ratio"] == pytest.approx(-1 / 3)
    assert_series_equal(benchmark, original)


def test_equivalent_aware_timezones_align_without_changing_the_return_index() -> None:
    returns = _returns([0.1, -0.1])
    times = pd.DatetimeIndex(returns.index).tz_localize("America/New_York")
    returns.index = times
    benchmark = pd.Series([0.05, 0.0], index=times.tz_convert("UTC").as_unit("ns"))
    risk_free = pd.Series([0.0, 0.0], index=times.tz_convert("America/Los_Angeles"))
    summary = performance_summary(
        returns, periods_per_year=2, risk_free=risk_free, benchmark=benchmark
    ).iloc[0]
    assert summary["relative_total_return"] == pytest.approx(-2 / 35)
    assert summary["information_ratio"] == pytest.approx(-1 / 3)
    assert_index_equal(return_path(returns).index, returns.index)


def test_python_dates_are_preserved_and_match_equivalent_naive_timestamps() -> None:
    dates = pd.Index([date(2024, 1, 2), date(2024, 1, 3)], name="period_end")
    returns = pd.Series([0.1, -0.1], index=dates)
    benchmark = _returns([0.1, -0.1])
    summary = performance_summary(
        returns, periods_per_year=2, risk_free=0.0, benchmark=benchmark
    ).iloc[0]
    assert summary["relative_total_return"] == pytest.approx(0.0)
    assert summary["annualized_tracking_error"] == 0.0
    assert pd.isna(summary["information_ratio"])
    assert_index_equal(return_path(returns).index, dates)


@pytest.mark.parametrize("argument", ["benchmark", "risk_free"])
@pytest.mark.parametrize("mismatch", ["shorter", "shifted", "reversed", "awareness"])
def test_comparison_series_require_the_same_ordered_instants(argument: str, mismatch: str) -> None:
    returns = _returns([0.1, -0.1])
    comparison = _returns([0.0, 0.0])
    if mismatch == "shorter":
        comparison = comparison.iloc[:1]
    elif mismatch == "shifted":
        comparison.index = comparison.index + pd.Timedelta(days=1)
    elif mismatch == "reversed":
        comparison = comparison.iloc[::-1]
    else:
        comparison.index = pd.DatetimeIndex(comparison.index).tz_localize("UTC")
    arguments = {"risk_free": 0.0, argument: comparison}
    with pytest.raises(ValueError):
        performance_summary(returns, periods_per_year=2, **arguments)


@pytest.mark.parametrize("argument", ["returns", "benchmark", "risk_free"])
def test_missing_periods_are_not_filled_dropped_or_hidden_by_alignment(argument: str) -> None:
    returns = _returns([0.1, -0.1])
    missing = pd.Series([0.0, pd.NA], index=returns.index, dtype="Float64")
    if argument == "returns":
        with pytest.raises(ValueError):
            return_path(missing)
        with pytest.raises(ValueError):
            performance_summary(missing, periods_per_year=2, risk_free=0.0)
    else:
        arguments = {"risk_free": 0.0, argument: missing}
        with pytest.raises(ValueError):
            performance_summary(returns, periods_per_year=2, **arguments)


def test_total_loss_is_absorbing_but_later_arithmetic_returns_remain_in_the_sample() -> None:
    returns = _returns([-1.0, 1.0, 0.5])
    path = return_path(returns)
    assert path["wealth_index"].tolist() == [0.0, 0.0, 0.0]
    assert path["cumulative_return"].tolist() == [-1.0, -1.0, -1.0]
    assert path["drawdown"].tolist() == [-1.0, -1.0, -1.0]
    summary = performance_summary(returns, periods_per_year=3, risk_free=0.0).iloc[0]
    assert summary["n_periods"] == 3
    assert summary["total_return"] == -1.0
    assert summary["annualized_return"] == -1.0
    assert summary["max_drawdown"] == -1.0
    assert summary["annualized_volatility"] == pytest.approx(sqrt(13) / 2)
    assert summary["sharpe_ratio"] == pytest.approx(1 / sqrt(13))


def test_zero_benchmark_wealth_makes_relative_wealth_undefined() -> None:
    returns = _returns([0.1, -0.1])
    benchmark = _returns([-1.0, 0.1])
    summary = performance_summary(
        returns, periods_per_year=2, risk_free=0.0, benchmark=benchmark
    ).iloc[0]
    assert summary["benchmark_total_return"] == -1.0
    assert summary["benchmark_annualized_return"] == -1.0
    assert pd.isna(summary["relative_total_return"])
    assert summary["annualized_tracking_error"] == pytest.approx(1.3)
    assert summary["information_ratio"] == pytest.approx(9 / 13)


def test_small_positive_wealth_retains_relative_performance_when_totals_round_to_minus_one() -> (
    None
):
    returns = _returns([-0.9999999999] * 3)
    benchmark = _returns([-0.9999999998] * 3)
    summary = performance_summary(
        returns, periods_per_year=3, risk_free=0.0, benchmark=benchmark
    ).iloc[0]
    assert summary["total_return"] == -1.0
    assert summary["benchmark_total_return"] == -1.0
    assert summary["relative_total_return"] == pytest.approx(-0.875)


def test_empty_samples_keep_the_path_schema_and_report_undefined_metrics() -> None:
    returns = pd.Series([], dtype="float64", index=pd.DatetimeIndex([], name="period_end"))
    path = return_path(returns)
    assert path.empty
    assert {"wealth_index", "cumulative_return", "drawdown"}.issubset(path)
    assert_index_equal(path.index, returns.index)
    summary = performance_summary(returns, periods_per_year=252, risk_free=0.0)
    assert len(summary) == 1
    assert summary.iloc[0]["n_periods"] == 0
    assert summary.drop(columns="n_periods").isna().all().all()


def test_one_period_retains_growth_but_cannot_estimate_sample_risk() -> None:
    returns = _returns([0.1])
    summary = performance_summary(
        returns, periods_per_year=2, risk_free=0.0, benchmark=_returns([0.05])
    ).iloc[0]
    assert summary["n_periods"] == 1
    assert summary["total_return"] == pytest.approx(0.1)
    assert summary["annualized_return"] == pytest.approx(0.21)
    assert summary["benchmark_annualized_return"] == pytest.approx(0.1025)
    assert summary["max_drawdown"] == 0.0
    assert (
        summary[
            [
                "annualized_volatility",
                "sharpe_ratio",
                "annualized_tracking_error",
                "information_ratio",
            ]
        ]
        .isna()
        .all()
    )


def test_constant_nonzero_samples_have_zero_deviation_and_undefined_ratios() -> None:
    returns = _returns([0.1, 0.1, 0.1])
    summary = performance_summary(
        returns, periods_per_year=3, risk_free=0.0, benchmark=_returns([0.02, 0.02, 0.02])
    ).iloc[0]
    assert summary["annualized_volatility"] == 0.0
    assert summary["annualized_tracking_error"] == 0.0
    assert pd.isna(summary["sharpe_ratio"])
    assert pd.isna(summary["information_ratio"])
    assert summary["total_return"] == pytest.approx(0.331)


def test_subtraction_roundoff_cannot_create_an_enormous_sharpe_or_information_ratio() -> None:
    returns = _returns([0.1, 0.2, 0.3])
    comparison = _returns([0.0, 0.1, 0.2])
    summary = performance_summary(
        returns, periods_per_year=3, risk_free=comparison, benchmark=comparison
    ).iloc[0]
    assert pd.isna(summary["sharpe_ratio"])
    assert pd.isna(summary["information_ratio"])
    assert summary["annualized_volatility"] == pytest.approx(0.1 * sqrt(3))

    # A specified variation larger than floating precision still produces a ratio.
    comparison.iloc[-1] -= 1e-8
    resolved = performance_summary(
        returns, periods_per_year=3, risk_free=comparison, benchmark=comparison
    ).iloc[0]
    assert resolved["sharpe_ratio"] == pytest.approx(30_000_001.0)
    assert resolved["information_ratio"] == pytest.approx(30_000_001.0)


def test_tiny_supplied_returns_survive_compounding_without_cancellation() -> None:
    returns = _returns([1e-12, 1e-12, 1e-12])
    path = return_path(returns)
    assert path["cumulative_return"].iloc[-1] == pytest.approx(
        3.000000000003e-12, rel=1e-6, abs=0.0
    )
    summary = performance_summary(returns, periods_per_year=3, risk_free=0.0).iloc[0]
    assert summary["total_return"] == pytest.approx(3.000000000003e-12, rel=1e-6, abs=0.0)
    assert summary["annualized_return"] == pytest.approx(3.000000000003e-12, rel=1e-6, abs=0.0)


def test_unrepresentable_compounded_wealth_fails_instead_of_returning_infinity() -> None:
    returns = _returns([1e308, 1e308])
    with pytest.raises(ValueError):
        return_path(returns)
    with pytest.raises(ValueError):
        performance_summary(returns, periods_per_year=2, risk_free=0.0)


def test_wealth_underflow_cannot_create_false_ruin_followed_by_recovery() -> None:
    returns = _returns([-0.9999999999] * 40 + [9999999999.0] * 40)
    with pytest.raises(ValueError):
        return_path(returns)


@pytest.mark.parametrize("values", [[-1.01], [float("inf")], [float("nan")], [True], ["0.1"], [1j]])
def test_invalid_simple_returns_fail(values: list) -> None:
    returns = _returns(values)
    with pytest.raises(ValueError):
        return_path(returns)
    with pytest.raises(ValueError):
        performance_summary(returns, periods_per_year=252, risk_free=0.0)


@pytest.mark.parametrize("periods", [0.0, -1.0, float("inf"), float("nan"), True, "252"])
def test_periods_per_year_requires_an_explicit_positive_finite_number(periods: object) -> None:
    with pytest.raises(ValueError):
        performance_summary(_returns([0.1]), periods_per_year=periods, risk_free=0.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("rate", [-1.01, float("inf"), float("nan"), True, "0"])
def test_risk_free_requires_a_valid_per_period_simple_return(rate: object) -> None:
    with pytest.raises(ValueError):
        performance_summary(_returns([0.1]), periods_per_year=252, risk_free=rate)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "index",
    [
        pd.Index([1, 2]),
        pd.Index(["2024-01-02", "2024-01-03"]),
        pd.DatetimeIndex(["2024-01-03", "2024-01-02"]),
        pd.DatetimeIndex(["2024-01-02", "2024-01-02"]),
        pd.DatetimeIndex(["2024-01-02", pd.NaT]),
    ],
)
def test_return_indices_must_identify_unique_chronological_periods(index: pd.Index) -> None:
    returns = pd.Series([0.1, -0.1], index=index)
    with pytest.raises(ValueError):
        return_path(returns)
    with pytest.raises(ValueError):
        performance_summary(returns, periods_per_year=252, risk_free=0.0)


def test_retained_paths_and_summaries_preserve_values_and_interpretation(tmp_path: Path) -> None:
    returns = _returns([0.1, -0.1])
    returns.index = pd.DatetimeIndex(returns.index).tz_localize("America/New_York")
    path = return_path(returns)
    summary = performance_summary(returns, periods_per_year=12, risk_free=0.001)
    for filename, frame in [("path", path), ("summary", summary)]:
        destination = tmp_path / f"{filename}.parquet"
        frame.to_parquet(destination, engine="pyarrow", index=True)
        restored = pd.read_parquet(destination, engine="pyarrow")
        assert_frame_equal(restored, frame)
        assert metadata(restored) == metadata(frame)
    assert metadata(summary)["periods_per_year"] == 12
    assert metadata(summary)["risk_free_convention"] == (
        "arithmetic difference from per-period simple returns"
    )
    assert metadata(summary)["standard_deviation_ddof"] == 1
