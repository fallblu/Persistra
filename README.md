# Persistra

Persistra is a Python library for financial data acquisition and research. It
fetches Alpha Vantage market data and FRED/ALFRED economic data as pandas
DataFrames. It prepares causal inputs, selects historical vintages, normalizes
split units, builds forward labels and chronological splits, measures signals,
and analyzes caller-supplied periodic returns.

Callers choose data, availability assumptions, models, and storage. Persistra is
independent of Trading Engine. Portfolio accounting, order simulation, and
execution belong outside this package.

## Install

Use Python 3.12 on Linux. From a local checkout, install with
[uv](https://docs.astral.sh/uv/):

```bash
uv venv --python 3.12
uv pip install .
```

## Quick start

Set `PERSISTRA_ALPHAVANTAGE_API_KEY` and `PERSISTRA_FRED_API_KEY` outside Git,
or pass `api_key=` to the corresponding client. Your account must have access
to the requested endpoints. This example makes live provider requests:

```python
# Live
from persistra.alphavantage import AlphaVantage
from persistra.fred import Fred
from persistra.metadata import metadata

with AlphaVantage() as market:
    bars = market.daily("IBM", outputsize="compact")

with Fred() as economic:
    vintages = economic.revisions("GDP", start="2020-01-01", end="2020-12-31")

print(metadata(bars))
```

Context managers close HTTP sessions. Returned timestamps and adjusted prices
do not establish historical availability, bar completion, or live freshness.
Supply those assumptions explicitly when preparing research inputs.

## Documentation

- [Examples](docs/examples.md): public API recipes, with live acquisition blocks
  and offline examples for preparation, diagnostics, persistence, and performance.
- [Research conventions](docs/conventions.md): time, price units, missing data,
  evaluation rules, return formulas, and provider failures.

Public docstrings specify arguments, output columns, and errors.

## Develop

Run the full development check from the repository root:

```bash
make check
```

This installs the package and locked development dependencies, then runs Ruff
lint and format checks, Pyright in standard mode, and pytest. Tests run offline.
CI uses the same command on Python 3.12 on Linux.

Use `main` with short descriptive branches when useful. Keep commits small and
coherent. Use conventional subjects, such as `docs: simplify guides`, without
bodies or trailers. Run `make check` before committing. Issues and pull requests
are optional. Pushes, merges, version changes, tags, publication, and public
cutovers require the owner's explicit direction.
