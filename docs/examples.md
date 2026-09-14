# Examples

These recipes cover Persistra's public API. Install the checkout on Python 3.12
on Linux as described in the [README](../README.md#install). See
[Research conventions](conventions.md) for time, units, and evaluation rules.

Each Python block includes its own imports and inputs. Copy a block into a file
and run it with `.venv/bin/python`, or paste it into a Python session. Blocks
marked **Live** make provider requests and require credentials and endpoint
access. All other blocks run offline with synthetic inputs. Assertions check
expected results. Persistence examples use temporary Parquet files.

Prices, dates, and returns are illustrative. The examples demonstrate mechanics;
they do not establish investment performance or historical data availability.
Live results depend on the provider and account.

## Contents

| API | Example |
| --- | --- |
| `AlphaVantage`, `Fred`, `close()` | [1. Configure and close clients](#1-configure-and-close-clients) |
| `AlphaVantage.daily()` | [2. Daily equity bars](#2-daily-equity-bars) |
| `AlphaVantage.intraday()` | [3. Intraday equity bars](#3-intraday-equity-bars) |
| `AlphaVantage.quotes()` | [4. Bulk daily snapshots](#4-bulk-daily-snapshots) |
| `AlphaVantage.bid_ask()` | [5. Bid and ask snapshots](#5-bid-and-ask-snapshots) |
| `AlphaVantage.splits()`, `dividends()` | [6. Corporate action records](#6-corporate-action-records) |
| `AlphaVantage.index()` | [7. Index levels](#7-index-levels) |
| `AlphaVantage.fx_daily()`, `fx_intraday()` | [8. Currency rates](#8-currency-rates) |
| `Fred.observations()` | [9. Economic snapshots](#9-economic-snapshots) |
| `Fred.revisions()` | [10. Economic revision history](#10-economic-revision-history) |
| `metadata()` | [11. Inspect and retain metadata](#11-inspect-and-retain-metadata) |
| `next_session_open()` | [12. Map dates to session opens](#12-map-dates-to-session-opens) |
| `select_vintages()` | [13. Select economic vintages](#13-select-economic-vintages) |
| `align_available()` | [14. Align available observations](#14-align-available-observations) |
| `split_normalize()` | [15. Normalize split units](#15-normalize-split-units) |
| `forward_returns()` | [16. Build forward labels](#16-build-forward-labels) |
| `chronological_split()` | [17. Split training and evaluation rows](#17-split-training-and-evaluation-rows) |
| `walk_forward_splits()` | [18. Create rolling and expanding folds](#18-create-rolling-and-expanding-folds) |
| `information_coefficients()` | [19. Measure signal correlation](#19-measure-signal-correlation) |
| `quantile_returns()` | [20. Summarize signal bins](#20-summarize-signal-bins) |
| `return_path()` | [21. Compound supplied returns](#21-compound-supplied-returns) |
| `performance_summary()` | [22. Summarize supplied performance](#22-summarize-supplied-performance) |
| `persistra.errors` | [23. Handle failures](#23-handle-failures) |

## 1. Configure and close clients

Set `PERSISTRA_ALPHAVANTAGE_API_KEY` and `PERSISTRA_FRED_API_KEY` outside Git, or
pass `api_key=` explicitly. Context managers close the clients' HTTP sessions,
including when a request raises an exception.

**Live.** The example rate budgets are caller choices. Set them to match your
account and coordinate all clients or processes sharing a key.

```python
# Live
from persistra.alphavantage import AlphaVantage
from persistra.fred import Fred

with AlphaVantage(timeout=20.0, retries=2, requests_per_minute=30) as market:
    bars = market.daily("IBM", outputsize="compact")

with Fred(timeout=20.0, retries=2, requests_per_minute=60) as economic:
    observations = economic.observations("GDP", as_of="2024-07-31")

print(bars.head())
print(observations.tail())
```

Defaults are `timeout=20.0`, `retries=2`, and 150 requests per minute for
Alpha Vantage or 120 for FRED. Pacing applies within each client. The timeout
follows Requests' connection/read behavior; it is not a total request deadline.
Use clients sequentially. Persistra does not cache responses.

**Live.** When a context manager does not fit the caller's lifecycle, call
`close()` in `finally`. The same pattern works with either client.

```python
# Live
import os

from persistra.alphavantage import AlphaVantage

client = AlphaVantage(api_key=os.environ["PERSISTRA_ALPHAVANTAGE_API_KEY"])
try:
    bars = client.daily("IBM", outputsize="compact")
    print(bars.tail())
finally:
    client.close()
```

## 2. Daily equity bars

**Live.** Fetch the latest 100 daily bars with `outputsize="compact"`, or request
the full available history with `outputsize="full"` (the default).

```python
# Live
from persistra.alphavantage import AlphaVantage
from persistra.metadata import metadata

with AlphaVantage() as market:
    bars = market.daily("IBM", outputsize="compact")

print(bars[["date", "close_raw", "volume_raw", "provider_adjusted_close"]].tail())
print(metadata(bars))
```

The frame also contains `open_raw`, `high_raw`, and `low_raw`. `date` contains
Python dates. Raw OHLCV remains separate from the provider's currently adjusted
close. The adjusted close does not establish the history known at an earlier
decision. Fetch corporate actions with their own methods.

## 3. Intraday equity bars

**Live.** Request a historical month explicitly. Omit `month` for recent data;
the default entitlement is `"realtime"`. Choose `"delayed"` or `"historical"`
when appropriate for the request and account.

```python
# Live
from persistra.alphavantage import AlphaVantage
from persistra.metadata import metadata

with AlphaVantage() as market:
    bars = market.intraday(
        "IBM",
        interval="5min",
        month="2024-06",
        outputsize="full",
        extended_hours=False,
        entitlement="historical",
    )

print(bars[["timestamp", "open_raw", "close_raw", "volume_raw"]].head())
print(metadata(bars)["timezone"])
```

Supported intervals are `1min`, `5min`, `15min`, `30min`, and `60min`; the default
is `1min`. Compact output requests up to 100 bars. Full output covers the selected
month or trailing 30 days. `extended_hours=True` includes extended sessions.
Prices are unadjusted. Timestamps use the provider's timezone. Their labels do not
establish bar boundaries, completion, or historical availability.

## 4. Bulk daily snapshots

**Live.** Supply 1–100 distinct US symbols as a sequence of separate strings.
Compare requested symbols with returned rows to detect absent symbols.

```python
# Live
from persistra.alphavantage import AlphaVantage
from persistra.metadata import metadata

with AlphaVantage() as market:
    quotes = market.quotes(["IBM", "AAPL", "MSFT"])

requested = metadata(quotes)["requested_symbols"]
missing = sorted(set(requested) - set(quotes["symbol"]))
print(quotes[["symbol", "provider_timestamp", "close", "change_percent", "volume"]])
print("Absent symbols:", missing)
```

These are daily snapshots. Columns also include `open`, `high`, `low`,
`previous_close`, `change`, `extended_hours_quote`, `extended_hours_change`, and
`extended_hours_change_percent`. Percentage fields use percentage points:
`2.5` means 2.5%. Extended-hours fields remain separate and may be missing.
`provider_timestamp` is naive because its timezone is unspecified.

## 5. Bid and ask snapshots

**Live.** Inspect quoted prices and sizes without replacing zeros.

```python
# Live
from persistra.alphavantage import AlphaVantage

with AlphaVantage() as market:
    snapshot = market.bid_ask(["IBM", "AAPL", "MSFT"])

print(snapshot[["symbol", "provider_timestamp", "bid_price", "ask_price", "bid_size", "ask_size"]])
positive_ordered = (
    (snapshot["bid_price"] > 0)
    & (snapshot["ask_price"] > 0)
    & (snapshot["ask_price"] >= snapshot["bid_price"])
)
print("Rows with positive, ordered quotes:", int(positive_ordered.sum()))
```

The same symbol count and missing-symbol rules apply as for `quotes()`. Size units
and timestamp timezone are unspecified. Zero prices and sizes remain valid source
values, including closed-market responses. The filter above checks price order;
it does not establish freshness or executable liquidity. Supply each endpoint's
symbol spelling explicitly; Persistra does not map identities between endpoints.

## 6. Corporate action records

**Live.** Fetch splits and dividends separately from bars.

```python
# Live
from persistra.alphavantage import AlphaVantage

with AlphaVantage() as market:
    splits = market.splits("AAPL")
    dividends = market.dividends("AAPL")

print(splits[["effective_date", "split_factor"]].tail())
print(dividends[["ex_dividend_date", "declaration_date", "amount"]].tail())
print("No split records:", splits.empty)
print("No dividend records:", dividends.empty)
```

`split_factor` means new shares per old share: `4.0` denotes a four-for-one split.
The effective date does not supply announcement time or historical availability.
For normalization, the caller must establish `effective_at` and `available_at`.

Dividend output also contains `record_date` and `payment_date`. Missing optional
dates remain `None`. Currency, ordinary/special classification, and the amount's
adjustment convention are unspecified. Empty action lists return empty tables.
Persistra does not account for dividend claims, payments, or cash.

## 7. Index levels

**Live.** Request OHLC index levels at a chosen frequency.

```python
# Live
from persistra.alphavantage import AlphaVantage

with AlphaVantage() as market:
    levels = market.index("SPX", interval="weekly")

print(levels[["date", "open", "high", "low", "close"]].tail())
```

Supported symbols are `SPX`, `NDX`, `COMP`, `VIX`, and `RUT`. Intervals are
`daily` (default), `weekly`, and `monthly`. Values use index points. Dates are
provider period labels without exact period boundaries or availability. These
levels do not represent dividend-inclusive portfolio returns.

## 8. Currency rates

**Live.** The first currency is the base; the second is the quote currency.
EUR/USD values are US dollars per euro.

```python
# Live
from persistra.alphavantage import AlphaVantage

with AlphaVantage() as market:
    daily = market.fx_daily("EUR", "USD", outputsize="compact")
    intraday = market.fx_intraday("EUR", "USD", interval="15min", outputsize="compact")

print(daily[["date", "open_raw", "high_raw", "low_raw", "close_raw"]].tail())
print(intraday[["timestamp", "close_raw"]].tail())
```

Use three-letter fiat currency codes. FX frames have no volume. Daily output
defaults to `full`; compact requests 100 rows. Intraday defaults to `5min` and
`compact`, with the same interval choices as equity intraday. Full intraday output
requests all available observations. Intraday timestamps use the provider's
timezone. The latest daily bar may still be developing.

## 9. Economic snapshots

**Live.** Pin `as_of` for a reproducible snapshot request. `start` and `end` bound
economic observation dates inclusively, rather than publication dates.

```python
# Live
from persistra.fred import Fred
from persistra.metadata import metadata

with Fred() as economic:
    snapshot = economic.observations(
        "GDP", start="2023-01-01", end="2024-04-01", as_of="2024-07-31"
    )

print(snapshot[["observation_date", "value", "realtime_start", "realtime_end"]])
print(metadata(snapshot)["series_metadata"])
```

Dates accept Python dates or `YYYY-MM-DD` strings. If omitted, `as_of` is today's
UTC date, pinned across the request's pages. Both real-time columns equal the
snapshot date. They do not establish first publication, so this frame cannot be
used with `select_vintages()`.

Values retain native units and frequency without filling or aggregation. A FRED
missing-value marker becomes `NaN` while its observation row remains present.
Read the dated series metadata for units, frequency, and seasonal adjustment.

## 10. Economic revision history

**Live.** Fetch revision intervals for the selected economic observation dates.

```python
# Live
from datetime import date

from persistra.fred import Fred

with Fred() as economic:
    revisions = economic.revisions("GDP", start="2020-01-01", end="2020-12-31")

print(revisions.head())
print("Rows per observation:", revisions.groupby("observation_date").size())
print("Open-ended intervals:", int((revisions["realtime_end"] == date.max).sum()))
```

One economic observation can have several revisions. `realtime_start` and
`realtime_end` are inclusive knowledge dates. Open-ended `9999-12-31` remains a
Python date; do not coerce it into a nanosecond timestamp. The method requests the
complete real-time domain for the chosen observation dates. Use these intervals
with `select_vintages()` and an explicit availability policy.

## 11. Inspect and retain metadata

`metadata()` returns a JSON-compatible copy of a frame's or Series' interpretation
metadata. This example creates a derived frame offline, saves it to a temporary
Parquet file, and checks the restored values, index, and metadata.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from pandas.testing import assert_frame_equal

from persistra.labels import forward_returns
from persistra.metadata import metadata

prices = pd.Series([100.0, 102.0, 101.0], index=pd.date_range("2024-01-01", periods=3))
labels = forward_returns(prices, horizon=1, price_kind="split_normalized_price")
details = metadata(labels)
assert details["horizon"] == 1
assert details["units"] == "fractional return"

details["horizon"] = 99
assert metadata(labels)["horizon"] == 1  # The returned dictionary is a copy.

with TemporaryDirectory() as directory:
    path = Path(directory) / "labels.parquet"
    labels.to_parquet(path, engine="pyarrow", index=True)
    restored = pd.read_parquet(path, engine="pyarrow")
    assert_frame_equal(restored, labels, check_freq=False)
    assert metadata(restored) == metadata(labels)
```

Use a caller-chosen durable path to retain data beyond this example. Keep
`index=True` for observation labels or decision times. Acquisition tables carry
their time columns explicitly and can use `index=False`. See
[pandas Parquet options](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.to_parquet.html).

Metadata lives in `attrs["persistra"]` and the Parquet footer's `PANDAS_ATTRS` entry.
Acquired frames record `retrieved_at`; derived frames record `computed_at` and
retain known source identity and retrieval time. Neither establishes availability.
After transformations, review units and time meanings and update the stored
dictionary when needed. Metadata validation cannot detect stale interpretations.
Missing or malformed metadata raises `ValueError`.

## 12. Map dates to session opens

`next_session_open()` maps each complete local date to the following session open
in UTC. Input order, duplicate dates, and missing dates remain represented.

```python
import pandas as pd

from persistra.calendars import next_session_open

opens = next_session_open(["2021-07-02", "2021-07-06", None, "2021-07-02"], calendar="XNYS")

assert opens[0] == pd.Timestamp("2021-07-06T13:30:00Z")
assert opens[1] == pd.Timestamp("2021-07-07T13:30:00Z")
assert pd.isna(opens[2])
assert opens[3] == opens[0]
```

The Friday date maps to Tuesday because Monday is an exchange holiday. `XNYS`
is the default calendar. The calendar handles holidays and daylight saving time.
This is a conservative date-only policy; it does not infer the actual announcement
time. Inputs can be ISO dates, Python dates, or naive midnight timestamps.

## 13. Select economic vintages

`select_vintages()` chooses one usable revision per economic observation at one
aware decision time. This synthetic table uses the same required columns as
`Fred.revisions()`.

```python
from datetime import date

import pandas as pd

from persistra.vintages import select_vintages

revisions = pd.DataFrame(
    {
        "observation_date": [date(2021, 1, 1)] * 2,
        "realtime_start": [date(2021, 7, 1), date(2021, 7, 2)],
        "realtime_end": [date(2021, 7, 1), date.max],
        "value": [100.0, 110.0],
    }
)
before = select_vintages(revisions, "2021-07-06T13:34:59Z", publication_lag="5min")
after = select_vintages(revisions, "2021-07-06T13:35:00Z", publication_lag="5min")

assert before["value"].tolist() == [100.0]
assert before.loc[0, "expires_at"] == pd.Timestamp("2021-07-06T13:35:00Z")
assert after["value"].tolist() == [110.0]
assert after.loc[0, "available_at"] == pd.Timestamp("2021-07-06T13:30:00Z")
assert after.loc[0, "usable_at"] == pd.Timestamp("2021-07-06T13:35:00Z")
assert pd.isna(after.loc[0, "expires_at"])

missing = revisions.copy()
missing.loc[1, "value"] = float("nan")
selected = select_vintages(missing, "2021-07-06T13:35:00Z", publication_lag="5min")
assert len(selected) == 1
assert pd.isna(selected.loc[0, "value"])

gap = revisions.copy()
gap.loc[1, "realtime_start"] = date(2021, 7, 7)
assert select_vintages(gap, "2021-07-06T13:35:00Z", publication_lag="5min").empty
```

Availability uses the first session open after `realtime_start`, with the explicit
lag added for usability. Expiration applies the same policy to the day after the
inclusive `realtime_end`, plus the lag. Equality at expiration excludes the old
revision. Pass `publication_lag="0s"` for no additional delay, and `calendar=` to
choose a calendar other than `XNYS`.

Missing selected values stay missing. Validity gaps omit observations. Future
economic dates are excluded using the decision's local calendar date. Retained
end bounds and dated metadata can describe later revisions; do not use them as
predictors known at the decision.

## 14. Align available observations

`align_available()` selects the newest eligible economic time, then its latest
available revision. Supply one numeric value series and explicit aware timestamps.
Here, a late revision of an older observation cannot replace the newer observation.

```python
import pandas as pd

from persistra.alignment import align_available

observations = pd.DataFrame(
    {
        "observation_time": pd.to_datetime(
            ["2024-01-02T10:00Z", "2024-01-03T10:00Z", "2024-01-02T10:00Z"]
        ),
        "available_at": pd.to_datetime(
            ["2024-01-02T10:05Z", "2024-01-03T10:05Z", "2024-01-03T12:00Z"]
        ),
        "value": [10.0, 20.0, 99.0],
    }
)
decisions = pd.to_datetime(
    ["2024-01-02T10:09Z", "2024-01-02T10:10Z", "2024-01-03T12:05Z", "2024-01-04T10:01Z"]
)
aligned = align_available(observations, decisions, publication_lag="5min", max_staleness="1D")

assert pd.isna(aligned.iloc[0]["value"])
assert pd.isna(aligned.iloc[0]["observation_time"])
assert aligned.iloc[1]["value"] == 10.0
assert aligned.iloc[2]["value"] == 20.0
assert bool(aligned.iloc[3]["stale"])
assert pd.isna(aligned.iloc[3]["value"])
assert aligned.iloc[3]["age"] == pd.Timedelta("1D 1min")

missing = observations.copy()
missing.loc[1, "value"] = float("nan")
selected = align_available(
    missing, ["2024-01-03T12:05Z"], publication_lag="5min", max_staleness=None
)
assert pd.isna(selected.iloc[0]["value"])
assert selected.iloc[0]["observation_time"] == pd.Timestamp("2024-01-03T10:00Z")
```

The output index is `decision_time` in UTC. Columns retain `observation_time`,
`available_at`, `usable_at`, `value`, `age`, and `stale`. Age starts at economic
observation time, not publication time. Age equal to the limit is allowed;
`max_staleness=None` disables the limit. Missing availability excludes a source
row, and a selected missing value does not fall back to an older value.

Decisions must be unique and increasing. Duplicate observation-time/availability
pairs are ambiguous and raise `ValueError`. This helper does not expire FRED
intervals. Use `select_vintages()` for them; economic period dates need a
caller-defined meaning before they become generic observation instants.

## 15. Normalize split units

`split_normalize()` expresses one instrument's eligible raw history in the share
units at a decision. This synthetic example supplies both bar availability and
split availability explicitly.

```python
import pandas as pd

from persistra.prices import split_normalize

history = pd.DataFrame(
    {
        "timestamp": pd.to_datetime(["2024-06-03T20:00Z", "2024-06-04T13:30Z"]),
        "available_at": pd.to_datetime(["2024-06-03T20:01Z", "2024-06-04T13:31Z"]),
        "close_raw": [100.0, 50.0],
        "volume_raw": [1000.0, 2000.0],
    }
)
events = pd.DataFrame(
    {
        "effective_at": pd.to_datetime(["2024-06-04T13:30Z"]),
        "available_at": pd.to_datetime(["2024-06-03T12:00Z"]),
        "split_factor": [2.0],
    }
)
before = split_normalize(
    history, events, decision_time="2024-06-04T13:29Z", price_columns=["close_raw"]
)
after = split_normalize(
    history, events, decision_time="2024-06-04T13:31Z", price_columns=["close_raw"]
)

assert before["close_raw_split_normalized"].tolist() == [100.0]
assert after["close_raw"].tolist() == [100.0, 50.0]
assert after["split_factor_applied"].tolist() == [2.0, 1.0]
assert after["close_raw_split_normalized"].tolist() == [50.0, 50.0]
assert after["volume_raw_split_normalized"].tolist() == [2000.0, 2000.0]

close_only = split_normalize(
    history[["timestamp", "available_at", "close_raw"]],
    events,
    decision_time="2024-06-04T13:31Z",
    price_columns=["close_raw"],
    volume_column=None,
)
assert "volume_raw_split_normalized" not in close_only
```

By default, all four raw OHLC columns and `volume_raw` are required. Select custom
raw price columns with `price_columns=` and disable volume with `volume_column=None`.
A row exactly at the split's effective time already uses the new units. Events
must be both effective and available by the decision; bars must have both their
timestamp and availability at or before it. Future bars and events do not enter
an earlier decision's window.

Missing prices and volume remain missing. An empty event table is allowed when
it has the required columns. Split factors must be positive and finite. These
research prices exclude dividends. Keep the source history and events separately;
Alpha Vantage's effective dates alone cannot supply the required event instants.

## 16. Build forward labels

`forward_returns()` computes `price[i + horizon] / price[i] - 1`. The horizon counts
input rows. This example intentionally includes an intermediate missing price.

```python
import math

import pandas as pd

from persistra.labels import forward_returns

prices = pd.Series(
    [100.0, float("nan"), 110.0, 121.0],
    index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-05", "2024-01-08"]),
)
labels = forward_returns(prices, horizon=2, price_kind="split_normalized_price")

assert math.isclose(labels.iloc[0]["forward_return"], 0.10)
assert labels.iloc[0]["label_end"] == pd.Timestamp("2024-01-05")
assert pd.isna(labels.iloc[1]["forward_return"])
assert labels.iloc[1]["label_end"] == pd.Timestamp("2024-01-08")
assert labels.iloc[2:]["forward_return"].isna().all()
assert labels.iloc[2:]["label_end"].isna().all()

total_return_index = pd.Series([100.0, 103.0, 104.0], index=pd.date_range("2024-01-01", periods=3))
total_labels = forward_returns(total_return_index, horizon=1, price_kind="total_return_index")
assert math.isclose(total_labels.iloc[0]["forward_return"], 0.03)
```

Use positive finite prices in coherent units, or missing values, on a sorted,
unique date or DatetimeIndex. `split_normalized_price` excludes dividends;
`total_return_index` declares that the caller's levels include them. The helper
does not create that index or normalize raw prices. Naive dates are period labels,
not availability claims. Overlapping labels are evaluation outcomes and must not
be compounded as successive account returns.

## 17. Split training and evaluation rows

`chronological_split()` returns original index keys. Training endpoints must be
strictly before the evaluation boundary. An explicit end boundary excludes both
row labels and outcome endpoints at or beyond it.

```python
import pandas as pd

from persistra.labels import forward_returns
from persistra.splits import chronological_split

prices = pd.Series(range(100, 108), index=pd.date_range("2024-01-01", periods=8), dtype=float)
labels = forward_returns(prices, horizon=2, price_kind="split_normalized_price")
train_keys, evaluation_keys = chronological_split(
    labels, evaluation_start="2024-01-05", evaluation_end="2024-01-08"
)

assert train_keys.tolist() == list(pd.to_datetime(["2024-01-01", "2024-01-02"]))
assert evaluation_keys.tolist() == [pd.Timestamp("2024-01-05")]
assert pd.Timestamp("2024-01-03") not in train_keys  # Its endpoint equals the start boundary.

training = labels.loc[train_keys]
evaluation = labels.loc[evaluation_keys]
assert len(training) == 2
assert len(evaluation) == 1
assert len(labels) == 8  # Keep the source for coverage reporting.
```

Omit `evaluation_end` to include all remaining usable evaluation outcomes.
Missing returns or endpoints are excluded. Boundaries must match the index's
timezone awareness. Apply returned keys to your corresponding feature rows, fit
only on training information, and evaluate later rows.

## 18. Create rolling and expanding folds

`walk_forward_splits()` measures windows in input rows before missing-label
exclusion and purging. It returns a list of `(train_keys, evaluation_keys)` pairs.

```python
import pandas as pd

from persistra.labels import forward_returns
from persistra.splits import walk_forward_splits

prices = pd.Series(range(100, 112), index=pd.date_range("2024-01-01", periods=12), dtype=float)
labels = forward_returns(prices, horizon=1, price_kind="split_normalized_price")
rolling = walk_forward_splits(labels, train_size=4, evaluation_size=4)
expanding = walk_forward_splits(labels, train_size=4, evaluation_size=4, step=4, expanding=True)

assert len(rolling) == len(expanding) == 2
assert [len(train) for train, _ in rolling] == [3, 3]
assert [len(train) for train, _ in expanding] == [3, 7]
assert [len(evaluation) for _, evaluation in rolling] == [3, 3]

for train_keys, evaluation_keys in rolling:
    print("Training:", train_keys.tolist())
    print("Evaluation:", evaluation_keys.tolist())

short_blocks = walk_forward_splits(labels, train_size=4, evaluation_size=1)
assert all(evaluation.empty for _, evaluation in short_blocks)
```

The default `step` is `evaluation_size`. Only full evaluation blocks are returned.
Training endpoints must precede the block's first timestamp; evaluation endpoints
may equal its final timestamp. Purging does not extend a window to replace rows.
As the last assertion shows, a block can have no usable evaluation outcomes.

## 19. Measure signal correlation

`information_coefficients()` reports a correlation and coverage per group. Supply
already selected evaluation rows with a unique index and numeric `signal` and
`forward_return` columns. Returns use fractional units and must be at least -1.

```python
import math

import pandas as pd

from persistra.diagnostics import information_coefficients

samples = pd.DataFrame(
    {
        "decision_time": [pd.Timestamp("2024-01-02T21:00Z")] * 8,
        "horizon": [1] * 4 + [5] * 4,
        "signal": [1.0, 2.0, 3.0, 4.0] * 2,
        "forward_return": [-0.02, 0.0, 0.03, None, 0.04, 0.03, None, None],
    }
)
ic = information_coefficients(
    samples, by=["decision_time", "horizon"], price_kind="split_normalized_price"
)
assert math.isclose(ic.iloc[0]["ic"], 1.0)
assert ic["n_rows"].tolist() == [4, 4]
assert ic["n_pairs"].tolist() == [3, 2]
assert ic["label_coverage"].tolist() == [0.75, 0.5]
assert pd.isna(ic.iloc[1]["ic"])  # Default min_pairs is 3.

pearson = information_coefficients(
    samples,
    by=["decision_time", "horizon"],
    price_kind="split_normalized_price",
    method="pearson",
    min_pairs=2,
)
assert math.isclose(pearson.iloc[1]["ic"], -1.0)

constant = samples.iloc[:4].assign(signal=1.0)
undefined = information_coefficients(constant, by=None, price_kind="split_normalized_price")
assert pd.isna(undefined.iloc[0]["ic"])
assert undefined.iloc[0]["n_pairs"] == 3
```

Default Spearman correlation uses average ranks for ties. Pearson measures ordinary
correlation. `min_pairs` must be at least 2. A constant paired variable or too few
pairs leaves IC undefined while retaining counts. `label_coverage` is
`n_pairs / n_signal`, undefined when no signal is known.

Pass `by="decision_time"` for one horizon per decision, multiple column names for
separate groups, or `by=None` for deliberate pooling. Group values cannot be
missing. Horizons use their own available pairs; select a common sample yourself
when the comparison calls for it. IC does not establish significance or profitability.

## 20. Summarize signal bins

`quantile_returns()` forms bins from all known signals before excluding missing
outcomes. It returns counts, coverage, and fractional return statistics per bin.

```python
import math

import pandas as pd

from persistra.diagnostics import quantile_returns

samples = pd.DataFrame(
    {
        "decision_time": [pd.Timestamp("2024-01-02T21:00Z")] * 5,
        "signal": [1.0, 2.0, 3.0, 4.0, None],
        "forward_return": [-0.02, 0.0, 0.03, None, 0.50],
    }
)
bins = quantile_returns(
    samples, by="decision_time", price_kind="split_normalized_price", quantiles=2
)
assert bins["n_rows"].tolist() == [2, 2, 1]
assert bins["n_signal"].tolist() == [2, 2, 0]
assert bins["n_pairs"].tolist() == [2, 1, 0]
assert math.isclose(bins.iloc[0]["mean_return"], -0.01)
assert math.isclose(bins.iloc[1]["mean_return"], 0.03)
assert bins.iloc[1]["label_coverage"] == 0.5
assert pd.isna(bins.iloc[1]["std_return"])
assert pd.isna(bins.iloc[2]["quantile"])
assert pd.isna(bins.iloc[2]["mean_return"])

tied = samples.iloc[:4].assign(signal=1.0)
one_bin = quantile_returns(tied, by=None, price_kind="split_normalized_price", quantiles=5)
assert one_bin["quantile"].tolist() == [1]
assert one_bin["n_signal"].tolist() == [4]
```

The default is five quantiles. Binning uses
[pandas qcut](https://pandas.pydata.org/docs/reference/api/pandas.qcut.html) with
duplicate edges dropped. Ties stay together; small or tied samples may have fewer
bins than requested. Occupied bins are numbered from 1 in signal order. Constant
signals produce one bin with no separation.

`median_return` accompanies the shown mean. `std_return` uses sample standard
deviation and needs two pairs. Missing signals appear in a null-quantile row with
no return statistics. Bin means describe labels; they do not include simulated
weights, costs, turnover, or portfolio accounting.

## 21. Compound supplied returns

`return_path()` starts wealth at 1 and compounds successive, nonoverlapping simple
returns from one caller-supplied wealth process. Each row marks a period end.

```python
import math

import pandas as pd

from persistra.performance import return_path

returns = pd.Series([0.10, -0.10], index=pd.to_datetime(["2025-06-30", "2025-12-31"]))
path = return_path(returns)

assert math.isclose(path.iloc[0]["wealth_index"], 1.10)
assert math.isclose(path.iloc[1]["wealth_index"], 0.99)
assert math.isclose(path.iloc[1]["cumulative_return"], -0.01)
assert math.isclose(path.iloc[1]["drawdown"], -0.10)

losses = pd.Series([-0.20, -1.0, 0.50], index=pd.date_range("2024-01-01", periods=3))
loss_path = return_path(losses)
assert math.isclose(loss_path.iloc[0]["drawdown"], -0.20)
assert loss_path["wealth_index"].iloc[1:].tolist() == [0.0, 0.0]
assert loss_path["drawdown"].iloc[1:].tolist() == [-1.0, -1.0]
```

Drawdown includes the initial wealth baseline, so the first loss counts. A -100%
return leaves wealth at zero; later returns do not recapitalize the account.
Missing, infinite, or below-minus-one returns raise `ValueError`. Use a sorted,
unique date or DatetimeIndex. The caller establishes whether returns include
dividends and costs. Do not pass overlapping forward labels or signal-bin means.

## 22. Summarize supplied performance

`performance_summary()` returns one row. Set the number of periods per year and
the simple risk-free return per period explicitly.

```python
import math

import pandas as pd

from persistra.performance import performance_summary

returns = pd.Series([0.10, -0.10], index=pd.to_datetime(["2025-06-30", "2025-12-31"]))
summary = performance_summary(returns, periods_per_year=2, risk_free=0.0)
row = summary.iloc[0]

assert row["n_periods"] == 2
assert math.isclose(row["total_return"], -0.01)
assert math.isclose(row["annualized_return"], -0.01)
assert math.isclose(row["annualized_volatility"], 0.20)
assert row["sharpe_ratio"] == 0.0
assert math.isclose(row["max_drawdown"], -0.10)
assert pd.isna(row["benchmark_total_return"])
```

Annualization uses observation count, not elapsed calendar time. The caller must
establish consistent period lengths. Volatility uses sample standard deviation;
Sharpe uses arithmetic per-period excess returns and square-root annualization.
These scalings do not correct serial dependence. Metrics use fractional units,
drawdowns are nonpositive, and ratios are unitless.

Supply benchmark and risk-free Series on exactly the same periods. Convert an
annual effective risk-free rate before using it as a constant per-period rate.

```python
import math

import pandas as pd

from persistra.performance import performance_summary

periods = pd.date_range("2024-01-31", periods=4, freq="ME")
returns = pd.Series([0.02, -0.01, 0.03, 0.01], index=periods)
benchmark = pd.Series([0.01, -0.02, 0.02, 0.015], index=periods)
annual_effective_rate = 0.04
monthly_rate = (1.0 + annual_effective_rate) ** (1.0 / 12) - 1.0
risk_free = pd.Series(monthly_rate, index=periods)

summary = performance_summary(
    returns, periods_per_year=12, risk_free=risk_free, benchmark=benchmark
)
row = summary.iloc[0]
relative_growth = (1.0 + returns).prod() / (1.0 + benchmark).prod() - 1.0
assert math.isclose(row["relative_total_return"], relative_growth)
assert row["annualized_tracking_error"] > 0
assert pd.notna(row["information_ratio"])
print(summary.T)
```

The result includes `benchmark_total_return`, `benchmark_annualized_return`,
`relative_total_return`, `annualized_tracking_error`, and `information_ratio`.
Relative total return compares compounded gross growth. Tracking error and
information ratio use arithmetic return differences. Do not compound those
differences as account returns. The helpers do not intersect indices or fill
missing periods. Aware timezones may differ if they identify the same instants;
naive and aware indices cannot mix.

Empty input and one-period input retain explicitly undefined statistics.

```python
import pandas as pd

from persistra.performance import performance_summary, return_path

empty = pd.Series([], dtype=float, index=pd.DatetimeIndex([]))
assert return_path(empty).empty
empty_summary = performance_summary(empty, periods_per_year=12, risk_free=0.0)
assert empty_summary.loc[0, "n_periods"] == 0
assert pd.isna(empty_summary.loc[0, "total_return"])

single = pd.Series([0.02], index=pd.to_datetime(["2024-01-31"]))
single_summary = performance_summary(single, periods_per_year=12, risk_free=0.0)
assert pd.isna(single_summary.loc[0, "annualized_volatility"])
assert pd.isna(single_summary.loc[0, "sharpe_ratio"])

constant = pd.Series([0.02, 0.02], index=pd.to_datetime(["2024-01-31", "2024-02-29"]))
constant_summary = performance_summary(constant, periods_per_year=12, risk_free=0.0)
assert pd.isna(constant_summary.loc[0, "sharpe_ratio"])
```

Zero variability leaves ratios undefined, even with positive mean excess returns.
A small precision guard also suppresses ratios driven by subtraction roundoff;
see the [performance conventions](conventions.md#supplied-return-performance).
Relative total return is undefined if the benchmark's compounded wealth is zero.

## 23. Handle failures

All provider errors derive from `persistra.errors.ProviderError`. Catch a specific
subclass when the caller can take a corresponding action.

| Exception | Meaning |
| --- | --- |
| `AuthenticationError` | Missing or rejected API key |
| `EntitlementError` | Requested access is unavailable to the account |
| `RateLimitError` | Provider request allowance prevents acquisition |
| `RequestError` | HTTP or network failure |
| `ResponseError` | Response fields cannot be interpreted |
| `NoDataError` | Provider returned no observations |

**Live.** This example handles no observations separately and lets other provider
failures propagate after identifying their type.

```python
# Live
from persistra.alphavantage import AlphaVantage
from persistra.errors import NoDataError, ProviderError

try:
    with AlphaVantage() as market:
        bars = market.daily("IBM", outputsize="compact")
except NoDataError:
    print("No observations returned; no replacement data was created.")
except ProviderError as exc:
    print("Acquisition failed:", type(exc).__name__)
    raise
else:
    print("Acquired rows:", len(bars))
```

Clients already perform bounded retries for supported transient failures. Avoid
unbounded outer retry loops. Empty split or dividend lists are valid tables;
missing-valued observations are retained. Neither case is a `NoDataError`.

Invalid caller arguments raise `ValueError`. Handle them separately from provider
failures. This offline example shows that missing supplied returns are rejected.

```python
import pandas as pd

from persistra.performance import return_path

returns = pd.Series([0.01, float("nan")], index=pd.date_range("2024-01-01", periods=2))
try:
    return_path(returns)
except ValueError as exc:
    print("Invalid supplied returns:", exc)
else:
    raise AssertionError("Missing supplied returns must be rejected")
```
