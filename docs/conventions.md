# Research conventions

This reference defines data meaning, causal preparation, signal diagnostics,
and analysis of supplied returns. See [Examples](examples.md) for runnable
recipes. Public docstrings specify arguments, columns, and validation errors.

## Data and persistence

Clients return ordinary pandas DataFrames. Calendar dates remain Python `date`
values, including FRED's open-ended `9999-12-31`. Equity and FX intraday timestamps
use the provider's timezone. Bulk `provider_timestamp` values remain naive because
the provider supplies neither a timezone nor an exact event definition.

Each frame carries JSON-compatible metadata in `attrs["persistra"]`.
`persistra.metadata.metadata()` returns a copy and rejects missing or malformed
metadata. Acquisition fields identify the provider, dataset, and UTC
`retrieved_at`. Derived tables add `computed_at`, retain known source identity
and retrieval time, and record resulting units and time conventions. Neither
retrieval nor computation establishes historical availability. Unknown meanings
remain explicit. FRED metadata retains descriptions, units, frequency, and
seasonal adjustment by real-time interval.

Callers choose storage paths, retained data, and refreshes; clients do not cache
responses. Pandas with `engine="pyarrow"` retains attributes in Parquet's
`PANDAS_ATTRS` footer entry. Keep `index=True` when the index carries observation
labels or decision times. Acquisition tables carry explicit time columns and can
use `index=False`. See the [Parquet example](examples.md#11-inspect-and-retain-metadata).

Check metadata after loading or transforming data. Validation cannot detect
whether retained units or time meanings still describe the result; review and
update them yourself. Pandas can drop attributes or retain stale ones; `concat`
and `merge` propagate attributes only when they match. See
[pandas attribute behavior](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.attrs.html).

## Market prices and events

Equity bars use `open_raw`, `high_raw`, `low_raw`, `close_raw`, and `volume_raw`.
`daily()` keeps `provider_adjusted_close` separate; `intraday()` requests
unadjusted prices. See [Alpha Vantage's endpoint definitions](https://www.alphavantage.co/documentation/).
Today's adjusted history does not establish point-in-time history or raw
execution prices. Supply each endpoint's symbol spelling explicitly; Persistra
does not map identities between endpoints.

Intraday labels do not establish bar boundaries, completion, or availability.
`provider_last_refreshed` records the supplied refresh field, not historical
availability. FX prices use quote-currency units per base-currency unit and have
no volume. Index levels use index points; date labels do not establish exact
period boundaries or availability.

Bulk quote OHLCV describes daily snapshots. Extended-hours values remain separate;
percentage changes use percentage points. Missing requested symbols stay absent,
with the requested list retained in metadata. Bid/ask size units are unspecified.
Zero prices and sizes remain zero, including closed-market responses. Snapshots
do not establish executable prices, share quantities, or live freshness.

Split factors mean new shares per old share. Effective dates do not establish
announcement or availability times. Dividends preserve ex, declaration, record,
and payment dates where supplied; missing optional dates remain `None`.
Declaration dates have calendar precision. Currency, ordinary/special type, and
amount-adjustment convention are unspecified. Establish these meanings before
using records as ordinary cash dividends.

## Economic observations and vintages

FRED frames contain `observation_date`, `value`, `realtime_start`, and
`realtime_end`. Values retain native units and frequency without filling,
aggregation, or transformation. A provider `"."` becomes `NaN` without removing
its row. `start` and `end` bound economic observation dates inclusively.

`observations(as_of=...)` pins one snapshot date across all requests, defaulting
to today's UTC date. Both real-time columns equal that date; they do not establish
first publication. `revisions()` requests the complete real-time domain and
preserves inclusive validity intervals, with `9999-12-31` meaning open-ended.
An observation can have several revisions. These are date-based knowledge
intervals, not intraday release times. See FRED's
[real-time periods](https://fred.stlouisfed.org/docs/api/fred/realtime_period.html)
and [observation parameters](https://fred.stlouisfed.org/docs/api/fred/series_observations.html).
Series `provider_last_updated` describes refresh time, not observation availability.

`select_vintages()` accepts revisions and one aware decision time. It returns
one valid known vintage per observation date, retaining missing values and source
dates. It rejects snapshot metadata from `observations()`. Its UTC boundaries are:

| Field | Policy |
| --- | --- |
| `available_at` | First session open after the complete `realtime_start` date |
| `usable_at` | Availability plus the required nonnegative `publication_lag` |
| `expires_at` | First session open after `realtime_end + 1 calendar day`, plus the same lag; exclusive |

Open-ended intervals have no expiration. If several dates map to one open, the
latest valid vintage wins. A validity gap omits the observation. Future economic
dates are excluded using the decision's local calendar date. Economic dates
remain period labels. Retained end bounds and dated series metadata can record
later changes; they support interpretation and selection, not predictors known
at the decision.

## Availability and alignment

`next_session_open()` maps complete local dates to subsequent UTC session opens.
The default `XNYS` calendar uses US equity holidays and daylight saving rules
from `exchange_calendars`. A Friday before a Monday holiday maps to Tuesday.
Missing dates stay missing. This conservative date-only policy does not infer
an exact release time; accuracy depends on the installed calendar rules.

`align_available()` accepts one numeric `value` series with aware
`observation_time` and `available_at` columns. Supply `publication_lag` and
`max_staleness` explicitly; `None` disables the age limit. At each aware decision,
select the newest eligible economic time, then its latest available revision.
Both economic time and availability plus lag must be at or before the decision.
A late revision cannot displace a newer observation.

Missing availability excludes a row. A selected missing value stays missing.
Staleness measures elapsed time from the economic observation; equality with
the limit is allowed. Stale results mask the value but retain selected times,
`age`, and `stale`. Unmatched decisions retain missing values and times.
This helper does not expire FRED intervals; use `select_vintages()` for that.
Define how period dates map to observation instants before constructing a
generic timestamped series.

## Split normalization

`split_normalize()` takes one instrument's raw history with aware `timestamp`
and `available_at` columns, plus events with aware `effective_at`, `available_at`,
and positive finite `split_factor` values. Callers must establish these instants;
Alpha Vantage's effective date alone cannot supply event availability.

Retain bars whose timestamp and availability are at or before the decision.
Apply only events effective and available by then. For each earlier bar, multiply
the factors of eligible events strictly after its timestamp. Divide prices by
that product and multiply share volume by it. A bar exactly at an event's
effective time already uses new share units. Missing values stay missing, and
future bars or events cannot change an earlier decision's result.

The result retains raw fields and adds `{column}_split_normalized` columns and
`split_factor_applied`. Keep source history and events separately. These research
prices exclude dividends; Persistra does not account for claims, payments, or
cash. Do not aggregate corporate actions as OHLCV fields. A completed close may
inform a later eligible open without implying a fill at that close.

## Forward labels and evaluation

`forward_returns()` computes `price[i + horizon] / price[i] - 1` and retains
`label_end`. Horizons count input rows. Use positive finite prices in coherent
units, or missing values, on a sorted, unique DatetimeIndex or Python date index.
Naive indices are period labels, not availability claims.

Missing base or endpoint prices yield missing returns but retain known endpoints.
A horizon beyond the input has neither a return nor an endpoint. Intermediate
missing prices do not invalidate known endpoint returns. Declare
`price_kind="split_normalized_price"` to exclude dividends, or
`price_kind="total_return_index"` for caller-supplied levels that include them.
The helper does not normalize raw prices, build a total return index, or establish
the availability of today's adjusted history.

`chronological_split()` returns original training and evaluation index keys.
Training rows and endpoints must strictly precede `evaluation_start`; equality
is purged. Evaluation rows start inclusively. An explicit `evaluation_end`
excludes row labels and endpoints at or after it. Missing returns or endpoints
are excluded; retain source labels for coverage reporting.

`walk_forward_splits()` measures windows in input rows before exclusions.
Training uses a trailing window unless `expanding=True`; `step` defaults to
the evaluation size. Only full evaluation blocks are returned, and their outcome
endpoints must be at or before the block's final timestamp. Purging never extends
windows to replace rows. A fold can be empty. Overlapping labels cannot be
compounded as successive account returns.

## Signal diagnostics

Select evaluation rows before calling `information_coefficients()` or
`quantile_returns()`. Supply numeric `signal` and fractional `forward_return`
columns, with finite values or missingness, and the labels' `price_kind`.
Returns must be at least -1. These helpers do not construct labels or establish
historical availability.

Pass `by` explicitly: `"decision_time"` for cross-sectional groups,
`["decision_time", "horizon"]` for horizon comparisons, or `None` for pooling.
Each group uses its own sample; compare coverage or select a common sample.

| Count | Meaning |
| --- | --- |
| `n_rows` | All input rows in the group or bin |
| `n_signal` | Known signals |
| `n_pairs` | Complete signal/return pairs |
| `label_coverage` | `n_pairs / n_signal`; NaN without known signals |

IC uses complete pairs for Spearman correlation with average ranks for ties;
`method="pearson"` uses ordinary correlation. IC is NaN below `min_pairs`
(default 3) or when either paired variable is constant. Counts remain visible.
See [pandas correlation semantics](https://pandas.pydata.org/docs/reference/api/pandas.Series.corr.html).

Quantiles use all known signals before excluding missing outcomes.
[pandas qcut](https://pandas.pydata.org/docs/reference/api/pandas.qcut.html) drops
duplicate edges; occupied bins start at 1 in signal order. Ties and small samples
can reduce the bin count. Ties never split by row order; constant signals form
one bin. Missing signals have a null `quantile`, zero pairs, and NaN return
statistics. Means and medians use complete pairs; sample standard deviation
uses `ddof=1` and requires two pairs. Statistics without pairs are NaN.

Callers choose symbols, transformations, models, and training windows. A current
basket does not establish a survivorship-free historical universe. Fit on training
information and evaluate later data. IC and bin means are descriptive outcomes;
they do not model portfolio weights, costs, turnover, or significance. Shared
observations, overlapping horizons, serial dependence, and repeated model
selection complicate inference.

## Supplied return performance

`return_path()` and `performance_summary()` accept finite simple fractional
returns of at least -1 on a sorted, unique date or DatetimeIndex. Missing values
raise an error. Callers supply successive, nonoverlapping periods from one wealth
process and establish whether dividends and costs are included. These helpers
do not infer positions, fills, cash, or fees.

Wealth starts at 1 and compounds by `1 + r[t]`. Each row is a period end.
Cumulative return is wealth minus 1. Signed drawdown is wealth divided by its
running peak, minus 1; the peak includes initial wealth, so the first loss counts.
Maximum drawdown is the most negative value. A -100% return leaves wealth at zero.
Overflow and underflow to zero without a total-loss return raise errors.

For `n` observations and positive finite `P = periods_per_year`:

| Metric | Convention |
| --- | --- |
| Total return | Product of `1 + r[t]`, minus 1 |
| Annualized return | Gross growth raised to `P / n`, minus 1 |
| Annualized volatility | `std(r, ddof=1) * sqrt(P)` |
| Sharpe ratio | `mean(r - rf) / std(r - rf, ddof=1) * sqrt(P)` |
| Annualized tracking error | `std(r - benchmark, ddof=1) * sqrt(P)` |
| Information ratio | `mean(r - benchmark) / std(r - benchmark, ddof=1) * sqrt(P)` |
| Relative total return | Gross growth divided by benchmark gross growth, minus 1 |

Annualization counts observations; callers establish consistent period lengths.
Square-root scaling does not correct serial dependence. See
[Sharpe's time-dependence discussion](https://web.stanford.edu/~wfsharpe/art/sr/sr.htm).
`risk_free` is required as a per-period scalar, including explicit `0.0`, or a
Series. Convert an annual effective rate `a` with `(1 + a)**(1 / P) - 1` first.
Risk-free and optional benchmark Series must match every period. Aware timezones
may differ for the same instants; naive and aware indices cannot mix. Helpers
never intersect indices or fill gaps. Benchmark growth uses the same compounding
rules. Do not compound arithmetic excess or active returns as account returns.

Empty numeric input with a DatetimeIndex yields an empty path and a summary with
`n_periods=0` and NaN metrics. One observation leaves sample deviations and ratios
undefined. Ratios are NaN at zero variability, even with a positive mean, or when
sample deviation is at most `4 * float64 epsilon * max(abs(differences))`.
This roundoff guard leaves reported deviations unchanged. Benchmark metrics are
NaN without a benchmark; relative return is NaN at zero benchmark wealth.
Returns and deviations use fractional units, drawdowns are nonpositive, and
ratios are unitless.

## Requests and failures

Use clients sequentially. `requests_per_minute` defaults to 150 for Alpha Vantage
and 120 for FRED, spacing starts within each client. Match your account access and
coordinate clients or processes sharing a key. A client budget does not guarantee
account allowance or acquisition cadence. Establish refresh behavior, timestamp
meaning, bar completion, and sustained workload capacity with live evidence.

Both constructors default to `timeout=20.0` and `retries=2`. Timeout follows
[Requests' connection/read semantics](https://requests.readthedocs.io/en/latest/user/quickstart/#timeouts),
including socket inactivity, rather than a total wall-clock deadline. Network
timeouts, connection failures, rate responses, and selected transient HTTP
failures receive bounded retries. Authentication, entitlement, and malformed
responses fail directly. Valid `Retry-After` values are honored up to 60 seconds;
longer delays fail instead of sleeping indefinitely.

Errors in `persistra.errors` derive from `ProviderError`:

| Exception | Meaning |
| --- | --- |
| `AuthenticationError` | Missing or rejected API key |
| `EntitlementError` | Requested access is unavailable to the account |
| `RateLimitError` | Provider request allowance prevents acquisition |
| `RequestError` | HTTP or network failure |
| `ResponseError` | Response fields cannot be interpreted |
| `NoDataError` | Provider returned no observations |

Empty split or dividend lists are valid tables. Missing-valued observations
remain present; neither case is `NoDataError`. Invalid caller arguments raise
`ValueError`.
