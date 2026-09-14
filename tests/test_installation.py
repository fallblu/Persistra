"""Check that callers can import the installed package outside the checkout."""

import subprocess
import sys
from pathlib import Path


def test_import_from_another_directory(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "from persistra.alphavantage import AlphaVantage; "
            "from persistra.fred import Fred; "
            "from persistra.metadata import metadata",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
