# SPDX-License-Identifier: Apache-2.0
"""Check real turnover reports and mutations without another GPU run."""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile

from pair_report import summarize


def verify(result, mode):
    with redirect_stdout(StringIO()):
        summarize(result, mode)


def mutations(result, mode):
    verify(result, mode)
    data = result.read_text()
    changes = [
        ("aging\n", "control\n"),
        ("first=1", "first=0"),
        ("admit=2 slot=1", "admit=2 slot=0"),
        ("retired=1 cancelled=1", "retired=1 cancelled=0"),
        ("retired=1 cancelled=0", "retired=1 cancelled=1"),
        ("request=2 token=1 ", "request=1 token=1 "),
        ("request=0 token=512 ", "request=0 token=511 "),
        ("yield=47 ", "yield=46 "),
        ("pair=129 ", "pair=128 "),
        ("aged=1", "aged=0"),
        ("aged=2", "aged=1"),
        ("paired_seconds=", "paired_seconds=9"),
        ("paired_bytes=", "paired_bytes=-"),
        ("total_seconds=", "total_seconds=-"),
    ]
    if mode.startswith("queue-"):
        changes.extend([
            ("retired=2 cancelled=1", "retired=2 cancelled=0"),
            ("retired=2 cancelled=0", "retired=2 cancelled=1"),
            ("admit=5 slot=0", "admit=5 slot=1"),
            ("request=5 token=256 ", "request=5 token=255 "),
            ("aged=3", "aged=2"),
            ("pair=255 ", "pair=254 "),
            ("queue passed", ""),
        ])
    else:
        changes.append(("dynamic passed", ""))
    with tempfile.TemporaryDirectory() as work:
        out = Path(work) / "results"
        for before, after in changes:
            if before not in data:
                raise ValueError(f"missing mutation target {before}")
            out.write_text(data.replace(before, after, 1))
            try:
                verify(out, mode)
            except (ValueError, StopIteration):
                continue
            raise ValueError(f"mutation accepted {before} -> {after}")
    print(mode, "mutations rejected", len(changes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    for path in parser.parse_args().paths:
        mutations(path / "results", path.name)
