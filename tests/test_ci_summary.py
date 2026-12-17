from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci_summary.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ci_summary", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ci_summary() -> ModuleType:
    return _load()


SUITE = '<testsuite tests="10" failures="1" errors="0" skipped="2" time="3.5"/>'


def test_junit_counts_reads_a_testsuites_root(
    ci_summary: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(f"<testsuites>{SUITE}</testsuites>")
    counts = ci_summary.junit_counts(path)
    assert counts["passed"] == 7
    assert counts["failed"] == 1
    assert counts["skipped"] == 2
    assert counts["time"] == 3.5


def test_junit_counts_reads_a_bare_testsuite_root(
    ci_summary: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(SUITE)
    counts = ci_summary.junit_counts(path)
    assert (counts["tests"], counts["passed"], counts["failed"]) == (10, 7, 1)


def test_junit_counts_sums_several_suites(
    ci_summary: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(f"<testsuites>{SUITE}{SUITE}</testsuites>")
    assert ci_summary.junit_counts(path)["passed"] == 14


def test_coverage_summary_returns_total_and_lowest_files(
    ci_summary: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "coverage.xml"
    path.write_text(
        '<coverage line-rate="0.8234"><packages><package><classes>'
        '<class filename="a.py" line-rate="0.9"/>'
        '<class filename="b.py" line-rate="0.4"/>'
        '<class filename="c.py" line-rate="0.6"/>'
        "</classes></package></packages></coverage>"
    )
    total, lowest = ci_summary.coverage_summary(path, lowest=2)
    assert total == pytest.approx(82.34)
    assert lowest == [("b.py", pytest.approx(40.0)), ("c.py", pytest.approx(60.0))]


def test_locust_summary_reads_the_aggregated_row(
    ci_summary: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "locust-ci_stats.csv"
    path.write_text(
        "Type,Name,Request Count,Failure Count,95%\n"
        "POST,/score,100,1,900\n"
        ",Aggregated,120,1,850\n"
    )
    assert ci_summary.locust_summary(path) == {
        "requests": 120,
        "failures": 1,
        "p95_ms": 850,
    }


def test_audit_summary_reads_found_line(ci_summary: ModuleType) -> None:
    found = (
        "x\nFound 159 known vulnerabilities and no adverse project statuses "
        "in 283 packages\n"
    )
    clean = (
        "Found no known vulnerabilities and no adverse project statuses "
        "in 35 packages"
    )
    assert ci_summary.audit_summary(found) == (159, 283)
    assert ci_summary.audit_summary(clean) == (0, 35)
    assert ci_summary.audit_summary("network error") is None


@pytest.mark.parametrize("command", ["junit", "coverage", "locust", "audit"])
def test_missing_file_reports_not_produced(
    ci_summary: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    code = ci_summary.main(
        [command, str(tmp_path / "none.xml"), "--title", "Unit tests"]
    )
    assert code == 0
    assert "not produced" in capsys.readouterr().out


def test_main_junit_prints_a_markdown_table(
    ci_summary: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(SUITE)
    assert ci_summary.main(["junit", str(path), "--title", "Unit tests"]) == 0
    out = capsys.readouterr().out
    assert "| passed |" in out
    assert "| 7 |" in out
    assert "Unit tests" in out


def test_main_audit_prints_the_counts(
    ci_summary: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "audit.txt"
    path.write_text(
        "Found 3 known vulnerabilities and no adverse project statuses in 9 packages"
    )
    assert ci_summary.main(["audit", str(path), "--title", "Image"]) == 0
    out = capsys.readouterr().out
    assert "3" in out and "9" in out


def test_main_audit_reports_unreadable_output(
    ci_summary: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "audit.txt"
    path.write_text("error: failed to fetch advisories")
    assert ci_summary.main(["audit", str(path), "--title", "Image"]) == 0
    assert "no result" in capsys.readouterr().out


def test_locust_summary_reads_na_percentiles(
    ci_summary: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Locust writes N/A in every percentile when no request was made."""
    path = tmp_path / "locust-ci_stats.csv"
    path.write_text("Type,Name,Request Count,Failure Count,95%\n,Aggregated,0,0,N/A\n")
    assert ci_summary.main(["locust", str(path)]) == 0
    assert "| 0 | 0 | n/a |" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("command", "text"),
    [
        ("junit", "<testsuites><testsuite tests="),
        ("coverage", ""),
        ("locust", "Type,Name\n,/score\n"),
    ],
)
def test_unreadable_report_is_reported_not_raised(
    ci_summary: ModuleType,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    text: str,
) -> None:
    path = tmp_path / "report"
    path.write_text(text)
    assert ci_summary.main([command, str(path), "--title", "Report"]) == 0
    assert "**Report**: unreadable" in capsys.readouterr().out
