"""Markdown summaries of CI reports for `$GITHUB_STEP_SUMMARY`.

Standard library only, so it runs as `python3` on any runner.

Usage:
    python3 scripts/ci_summary.py junit junit.xml --title "Unit tests"
    python3 scripts/ci_summary.py coverage coverage.xml
    python3 scripts/ci_summary.py locust locust-ci_stats.csv
    python3 scripts/ci_summary.py audit audit.txt --title "Image dependencies"

A missing input file prints "not produced" and an unparsable one "unreadable",
both with exit 0: the step that should have written it has already failed the
job.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

_AUDIT_FOUND = re.compile(
    r"Found (no|\d+) known vulnerabilit(?:y|ies).*? in (\d+) packages?"
)


def junit_counts(path: Path) -> dict[str, float]:
    """Sum the counts of every test suite in a JUnit XML file.

    Args:
        path: JUnit XML with a `<testsuites>` or a `<testsuite>` root.

    Returns:
        `tests`, `passed`, `failed`, `errors`, `skipped` and `time` (seconds).
    """
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else root.iter("testsuite")
    counts = dict.fromkeys(("tests", "failed", "errors", "skipped", "time"), 0.0)
    for suite in suites:
        counts["tests"] += int(suite.get("tests", 0))
        counts["failed"] += int(suite.get("failures", 0))
        counts["errors"] += int(suite.get("errors", 0))
        counts["skipped"] += int(suite.get("skipped", 0))
        counts["time"] += float(suite.get("time", 0))
    counts["passed"] = (
        counts["tests"] - counts["failed"] - counts["errors"] - counts["skipped"]
    )
    return counts


def coverage_summary(
    path: Path, lowest: int = 5
) -> tuple[float, list[tuple[str, float]]]:
    """Read the total and the least-covered files from a Cobertura XML file.

    Args:
        path: `coverage.xml` written by `--cov-report=xml`.
        lowest: How many files to return.

    Returns:
        The total line coverage in percent, and the `lowest` files with their
        percent, lowest first.
    """
    root = ET.parse(path).getroot()
    total = float(root.get("line-rate", 0)) * 100
    files = [
        (cls.get("filename", "?"), float(cls.get("line-rate", 0)) * 100)
        for cls in root.iter("class")
    ]
    files.sort(key=lambda item: item[1])
    return total, files[:lowest]


def locust_summary(path: Path) -> dict[str, float]:
    """Read the `Aggregated` row of a Locust `*_stats.csv` file.

    Args:
        path: The stats CSV written by `locust --csv PREFIX`.

    Returns:
        `requests`, `failures` and `p95_ms`; `p95_ms` is NaN when Locust
        wrote `N/A`, which it does when no request was made.

    Raises:
        ValueError: When the file has no `Aggregated` row.
    """
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("Name") == "Aggregated":
                p95 = row["95%"]
                return {
                    "requests": int(row["Request Count"]),
                    "failures": int(row["Failure Count"]),
                    "p95_ms": float("nan") if p95 == "N/A" else float(p95),
                }
    raise ValueError(f"{path}: no Aggregated row")


def audit_summary(text: str) -> tuple[int, int] | None:
    """Read the result line of `uv audit`.

    Args:
        text: The command's output.

    Returns:
        (vulnerabilities, packages), or None when the output has no result
        line, for example after a network error.
    """
    match = _AUDIT_FOUND.search(text)
    if match is None:
        return None
    found, packages = match.groups()
    return (0 if found == "no" else int(found)), int(packages)


def _table(header: tuple[str, ...], row: tuple[object, ...]) -> str:
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        "| " + " | ".join(str(value) for value in row) + " |",
    ]
    return "\n".join(lines)


def _render(command: str, path: Path, title: str) -> str:
    if command == "junit":
        c = junit_counts(path)
        return f"**{title}**\n\n" + _table(
            ("passed", "failed", "errors", "skipped", "time (s)"),
            (
                int(c["passed"]),
                int(c["failed"]),
                int(c["errors"]),
                int(c["skipped"]),
                f"{c['time']:.1f}",
            ),
        )
    if command == "coverage":
        total, lowest = coverage_summary(path)
        lines = [f"**{title}**: {total:.1f}% of lines in `src/`", ""]
        lines += ["| least covered | lines |", "|---|---|"]
        lines += [f"| `{name}` | {percent:.0f}% |" for name, percent in lowest]
        return "\n".join(lines)
    if command == "locust":
        s = locust_summary(path)
        return f"**{title}**\n\n" + _table(
            ("requests", "failures", "p95 (ms)"),
            (
                int(s["requests"]),
                int(s["failures"]),
                "n/a" if math.isnan(s["p95_ms"]) else f"{s['p95_ms']:.0f}",
            ),
        )
    result = audit_summary(path.read_text(encoding="utf-8", errors="replace"))
    if result is None:
        return f"**{title}**: no result line in the audit output"
    vulnerabilities, packages = result
    return (
        f"**{title}**: {vulnerabilities} known vulnerabilities "
        f"in {packages} packages"
    )


_DEFAULT_TITLES = {
    "junit": "Tests",
    "coverage": "Coverage",
    "locust": "Load test",
    "audit": "Dependency audit",
}


def main(argv: list[str] | None = None) -> int:
    """Print the markdown summary of one report.

    Args:
        argv: Command-line arguments; `sys.argv[1:]` when None.

    Returns:
        0, also when the report is missing.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=sorted(_DEFAULT_TITLES))
    parser.add_argument("path", type=Path)
    parser.add_argument("--title")
    args = parser.parse_args(argv)
    title = args.title or _DEFAULT_TITLES[args.command]
    if not args.path.exists():
        print(f"**{title}**: not produced\n")
        return 0
    try:
        text = _render(args.command, args.path, title)
    except (ET.ParseError, ValueError, KeyError) as exc:
        text = f"**{title}**: unreadable ({exc})"
    print(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
