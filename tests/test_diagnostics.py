"""Check signal pairing, coverage, and bins that do not depend on future labels."""

from math import sqrt
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from persistra.diagnostics import information_coefficients, quantile_returns
from persistra.metadata import metadata

PRICE_KIND = "split_normalized_price"


def test_information_coefficients_keep_missing_sample_coverage_and_source_data() -> None:
    data = pd.DataFrame(
        {
            "signal": [1.0, 2.0, 3.0, float("nan"), 4.0],
            "forward_return": [0.1, 0.2, 0.3, 0.8, float("nan")],
        },
        index=[4, 8, 12, 16, 20],
    )
    original = data.copy(deep=True)
    row = information_coefficients(data, by=None, price_kind=PRICE_KIND).iloc[0]
    assert row["ic"] == pytest.approx(1.0)
    assert row["n_rows"] == 5
    assert row["n_signal"] == 4
    assert row["n_pairs"] == 3
    assert row["label_coverage"] == 0.75
    assert_frame_equal(data, original)


@pytest.mark.parametrize("method,expected", [("pearson", sqrt(27 / 28)), ("spearman", 1.0)])
def test_ic_uses_declared_linear_or_rank_correlation(method: str, expected: float) -> None:
    data = pd.DataFrame({"signal": [1.0, 2.0, 3.0], "forward_return": [0.1, 0.2, 0.4]})
    result = information_coefficients(data, by=None, price_kind=PRICE_KIND, method=method)
    assert result["ic"].iloc[0] == pytest.approx(expected)
    assert metadata(result)["method"] == method


def test_rank_ic_uses_average_ties_and_is_invariant_to_row_order() -> None:
    data = pd.DataFrame({"signal": [1.0, 1.0, 2.0, 3.0], "forward_return": [0.1, 0.2, 0.2, 0.4]})
    original = information_coefficients(data, by=None, price_kind=PRICE_KIND)
    reordered = information_coefficients(data.iloc[[3, 1, 0, 2]], by=None, price_kind=PRICE_KIND)
    assert original["ic"].iloc[0] == pytest.approx(5 / 6)
    assert_frame_equal(original, reordered)


def test_grouped_horizon_comparisons_use_each_groups_own_pairs() -> None:
    data = pd.DataFrame(
        {
            "decision_time": pd.to_datetime(["2026-01-05T14:00Z"] * 8 + ["2026-01-06T14:00Z"] * 4),
            "horizon": [1] * 4 + [5] * 4 + [1] * 4,
            "signal": [1.0, 2.0, 3.0, 4.0] * 3,
            "forward_return": [
                0.1,
                0.2,
                0.3,
                0.4,
                0.3,
                0.2,
                0.1,
                float("nan"),
                -0.1,
                -0.2,
                -0.3,
                -0.4,
            ],
        }
    )
    result = information_coefficients(data, by=["decision_time", "horizon"], price_kind=PRICE_KIND)
    assert result["ic"].tolist() == pytest.approx([1.0, -1.0, -1.0])
    assert result["n_pairs"].tolist() == [4, 3, 4]
    assert result["label_coverage"].tolist() == [1.0, 0.75, 1.0]
    assert result["horizon"].tolist() == [1, 5, 1]
    binned = quantile_returns(
        data, by=["decision_time", "horizon"], price_kind=PRICE_KIND, quantiles=2
    )
    assert binned["n_rows"].tolist() == [2] * 6
    assert binned["n_pairs"].tolist() == [2, 2, 2, 1, 2, 2]
    assert binned["mean_return"].tolist() == pytest.approx([0.15, 0.35, 0.25, 0.1, -0.15, -0.35])


@pytest.mark.parametrize(
    "signal,returns",
    [
        ([1.0, 1.0, 1.0], [0.1, 0.2, 0.3]),
        ([1.0, 2.0, 3.0], [0.1, 0.1, 0.1]),
        ([1.0, 2.0, 3.0], [0.1, 0.2, float("nan")]),
    ],
)
def test_undefined_ic_keeps_counts(signal: list[float], returns: list[float]) -> None:
    data = pd.DataFrame({"signal": signal, "forward_return": returns})
    result = information_coefficients(data, by=None, price_kind=PRICE_KIND)
    assert pd.isna(result["ic"].iloc[0])
    assert result["n_signal"].iloc[0] == 3
    assert result["n_pairs"].iloc[0] == len(data["forward_return"].dropna())


def test_minimum_pairs_is_explicit_and_missing_signal_has_no_coverage_denominator() -> None:
    data = pd.DataFrame({"signal": [1.0, 2.0], "forward_return": [0.1, 0.2]})
    row = information_coefficients(data, by=None, price_kind=PRICE_KIND, min_pairs=2).iloc[0]
    assert row["ic"] == pytest.approx(1.0)
    data["signal"] = float("nan")
    row = information_coefficients(data, by=None, price_kind=PRICE_KIND).iloc[0]
    assert row["n_rows"] == 2
    assert row["n_signal"] == row["n_pairs"] == 0
    assert pd.isna(row["label_coverage"])
    assert pd.isna(row["ic"])


def test_bins_use_all_known_signals_before_dropping_missing_forward_outcomes() -> None:
    data = pd.DataFrame(
        {"signal": [1.0, 2.0, 3.0, 4.0], "forward_return": [0.1, float("nan"), 0.3, 0.4]}
    )
    original = data.copy(deep=True)
    before = quantile_returns(data, by=None, price_kind=PRICE_KIND, quantiles=2)
    assert before["quantile"].tolist() == [1, 2]
    assert before["n_rows"].tolist() == [2, 2]
    assert before["n_pairs"].tolist() == [1, 2]
    assert before["label_coverage"].tolist() == [0.5, 1.0]
    assert before["mean_return"].tolist() == pytest.approx([0.1, 0.35])
    assert before["median_return"].tolist() == pytest.approx([0.1, 0.35])
    assert pd.isna(before["std_return"].iloc[0])
    assert before["std_return"].iloc[1] == pytest.approx(sqrt(0.005))
    assert_frame_equal(data, original)
    data.loc[1, "forward_return"] = 0.2
    after = quantile_returns(data, by=None, price_kind=PRICE_KIND, quantiles=2)
    assert after["n_rows"].tolist() == [2, 2]
    assert after["n_signal"].tolist() == [2, 2]
    assert after["mean_return"].tolist() == pytest.approx([0.15, 0.35])


def test_quantile_ties_are_never_split_by_row_order() -> None:
    data = pd.DataFrame(
        {"signal": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0], "forward_return": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}
    )
    before = quantile_returns(data, by=None, price_kind=PRICE_KIND, quantiles=3)
    after = quantile_returns(
        data.iloc[[3, 0, 5, 1, 4, 2]], by=None, price_kind=PRICE_KIND, quantiles=3
    )
    assert before["n_rows"].tolist() == [2, 2, 2]
    assert before["mean_return"].tolist() == pytest.approx([0.15, 0.35, 0.55])
    assert_frame_equal(before, after)


def test_duplicate_quantile_edges_collapse_bins_without_inventing_separation() -> None:
    data = pd.DataFrame({"signal": [1.0, 1.0, 1.0, 1.0, 2.0], "forward_return": [0.1] * 5})
    result = quantile_returns(data, by=None, price_kind=PRICE_KIND, quantiles=4)
    assert result["quantile"].tolist() == [1]
    assert result["n_rows"].tolist() == [5]
    assert result["std_return"].iloc[0] == 0.0
    assert metadata(result)["quantiles_requested"] == 4


def test_sparse_quantile_codes_are_numbered_by_occupied_bins() -> None:
    data = pd.DataFrame({"signal": [1.0, 2.0, 3.0], "forward_return": [0.1, 0.2, 0.3]})
    result = quantile_returns(data, by=None, price_kind=PRICE_KIND, quantiles=4)
    assert result["quantile"].tolist() == [1, 2, 3]
    assert result["n_rows"].tolist() == [1, 1, 1]


def test_constant_and_missing_signals_have_inspectable_but_distinct_coverage() -> None:
    data = pd.DataFrame(
        {"signal": [2.0, 2.0, float("nan")], "forward_return": [0.1, float("nan"), 0.9]}
    )
    result = quantile_returns(data, by=None, price_kind=PRICE_KIND)
    known, missing = result.iloc[0], result.iloc[1]
    assert known["quantile"] == 1
    assert known["n_rows"] == known["n_signal"] == 2
    assert known["n_pairs"] == 1
    assert known["label_coverage"] == 0.5
    assert known["mean_return"] == 0.1
    assert pd.isna(missing["quantile"])
    assert missing["n_rows"] == 1
    assert missing["n_signal"] == missing["n_pairs"] == 0
    for column in ("label_coverage", "mean_return", "median_return", "std_return"):
        assert pd.isna(missing[column])
    assert result["n_rows"].sum() == len(data)


def test_no_known_signals_or_outcomes_retain_missingness_and_counts() -> None:
    no_signals = pd.DataFrame({"signal": [None, pd.NA], "forward_return": [0.1, 0.2]})
    result = quantile_returns(no_signals, by=None, price_kind=PRICE_KIND)
    assert len(result) == 1
    assert result["quantile"].isna().tolist() == [True]
    assert result["n_rows"].iloc[0] == 2
    assert result["n_pairs"].iloc[0] == 0
    no_outcomes = pd.DataFrame({"signal": [1.0, 2.0], "forward_return": [float("nan")] * 2})
    result = quantile_returns(no_outcomes, by=None, price_kind=PRICE_KIND, quantiles=2)
    assert result["n_rows"].tolist() == [1, 1]
    assert result["n_pairs"].tolist() == [0, 0]
    assert result["label_coverage"].tolist() == [0.0, 0.0]
    for column in ("mean_return", "median_return", "std_return"):
        assert result[column].isna().tolist() == [True, True]


def test_nullable_values_and_total_return_units_are_supported() -> None:
    data = pd.DataFrame(
        {
            "signal": pd.Series([1, 2, 3, pd.NA], dtype="Int64"),
            "forward_return": pd.Series([-1.0, 0.0, 1.0, pd.NA], dtype="Float64"),
            "label_end": [pd.NaT] * 4,
        }
    )
    result = information_coefficients(data, by=None, price_kind="total_return_index")
    assert result["ic"].iloc[0] == pytest.approx(1.0)
    assert result["n_pairs"].iloc[0] == 3
    assert metadata(result)["price_kind"] == "total_return_index"


def test_group_columns_counts_missing_bin_and_metadata_survive_parquet(tmp_path: Path) -> None:
    data = pd.DataFrame(
        {
            "decision_time": pd.to_datetime(["2026-01-05T14:00Z"] * 3),
            "signal": [1.0, 2.0, float("nan")],
            "forward_return": [0.1, 0.2, 0.3],
        }
    )
    result = quantile_returns(data, by="decision_time", price_kind=PRICE_KIND, quantiles=2)
    path = tmp_path / "diagnostics.parquet"
    result.to_parquet(path, engine="pyarrow", index=False)
    restored = pd.read_parquet(path, engine="pyarrow")
    assert_frame_equal(restored, result)
    assert metadata(restored) == metadata(result)


def test_unused_categories_and_empty_inputs_do_not_invent_samples() -> None:
    data = pd.DataFrame(
        {
            "group": pd.Categorical(["a", "a", "a"], categories=["a", "b"]),
            "signal": [1.0, 2.0, 3.0],
            "forward_return": [0.1, 0.2, 0.3],
        }
    )
    result = information_coefficients(data, by="group", price_kind=PRICE_KIND)
    assert result["group"].tolist() == ["a"]
    assert result["n_rows"].tolist() == [3]
    for function in (information_coefficients, quantile_returns):
        empty = function(data.iloc[:0], by="group", price_kind=PRICE_KIND)
        assert empty.empty
        assert str(empty["n_pairs"].dtype) == "int64"


@pytest.mark.parametrize(
    "column,values",
    [
        ("signal", [1.0, float("inf")]),
        ("forward_return", [0.1, float("inf")]),
        ("forward_return", [0.0, -1.01]),
        ("signal", [True, False]),
        ("signal", ["1", "2"]),
    ],
)
def test_invalid_numeric_inputs_fail(column: str, values: list) -> None:
    data = pd.DataFrame({"signal": [1.0, 2.0], "forward_return": [0.1, 0.2]}).assign(
        **{column: values}
    )
    for function in (information_coefficients, quantile_returns):
        with pytest.raises(ValueError, match=column):
            function(data, by=None, price_kind=PRICE_KIND)


@pytest.mark.parametrize("by", [[], ["group", "group"], "absent", "signal", "n_pairs"])
def test_invalid_grouping_cannot_silently_change_samples(by: str | list[str]) -> None:
    data = pd.DataFrame({"group": ["a", "a"], "signal": [1.0, 2.0], "forward_return": [0.1, 0.2]})
    for function in (information_coefficients, quantile_returns):
        with pytest.raises(ValueError):
            function(data, by=by, price_kind=PRICE_KIND)


def test_missing_groups_and_duplicate_rows_fail_instead_of_losing_coverage() -> None:
    data = pd.DataFrame({"group": ["a", None], "signal": [1.0, 2.0], "forward_return": [0.1, 0.2]})
    for function in (information_coefficients, quantile_returns):
        with pytest.raises(ValueError, match="grouping columns cannot contain missing"):
            function(data, by="group", price_kind=PRICE_KIND)
        duplicate = data.copy()
        duplicate.index = [0, 0]
        with pytest.raises(ValueError, match="index must be unique"):
            function(duplicate, by=None, price_kind=PRICE_KIND)


@pytest.mark.parametrize("min_pairs", [1, True, 2.5])
def test_invalid_ic_options_fail(min_pairs: int) -> None:
    data = pd.DataFrame({"signal": [1.0, 2.0], "forward_return": [0.1, 0.2]})
    with pytest.raises(ValueError, match="min_pairs"):
        information_coefficients(data, by=None, price_kind=PRICE_KIND, min_pairs=min_pairs)


def test_invalid_method_quantile_count_and_price_convention_fail() -> None:
    data = pd.DataFrame({"signal": [1.0, 2.0], "forward_return": [0.1, 0.2]})
    with pytest.raises(ValueError, match="method"):
        information_coefficients(data, by=None, price_kind=PRICE_KIND, method="unknown")
    with pytest.raises(ValueError, match="quantiles"):
        quantile_returns(data, by=None, price_kind=PRICE_KIND, quantiles=0)
    for function in (information_coefficients, quantile_returns):
        with pytest.raises(ValueError, match="price_kind"):
            function(data, by=None, price_kind="raw")


def test_unrepresentable_correlation_and_bin_summaries_fail_explicitly() -> None:
    data = pd.DataFrame({"signal": [1e308, 1.1e308, 1.2e308], "forward_return": [0.1, 0.2, 0.3]})
    with pytest.raises(ValueError, match="numeric bounds"):
        information_coefficients(data, by=None, price_kind=PRICE_KIND, method="pearson")
    data["signal"] = [1.0, 2.0, 3.0]
    data["forward_return"] = 1e308
    with pytest.raises(ValueError, match="numeric bounds"):
        quantile_returns(data, by=None, price_kind=PRICE_KIND, quantiles=1)
