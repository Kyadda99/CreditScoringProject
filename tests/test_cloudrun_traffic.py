"""Tests for deploy/cloudrun/traffic.sh against a stub gcloud."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from test_cloudrun_deploy import _bash

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "deploy" / "cloudrun" / "traffic.sh"
ENV = {"CS_GCP_REGION": "europe-central2", "CS_RUN_SERVICE": "credit-scoring-api"}

STUB = """#!/usr/bin/env bash
echo "$*" >> "$STUB_LOG"
if [ -n "${STUB_FAIL:-}" ]; then
  echo "ERROR: PERMISSION_DENIED" >&2
  exit 1
fi
printf '%b' "$STUB_ROWS"
"""


def _run(
    tmp_path: Path, rows: str = "", *args: str, fail: bool = False
) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "gcloud"
    stub.write_bytes(STUB.encode())
    stub.chmod(0o755)
    env = {
        **os.environ,
        **ENV,
        "STUB_LOG": (tmp_path / "calls.log").as_posix(),
        "STUB_ROWS": rows,
        "STUB_BIN": str(bin_dir),
    }
    if fail:
        env["STUB_FAIL"] = "1"
    command = (
        'PATH="$(cygpath -u "$STUB_BIN" 2>/dev/null || echo "$STUB_BIN"):$PATH"; '
        'exec bash "$0" "$@"'
    )
    return subprocess.run(
        [_bash(), "-c", command, SCRIPT.as_posix(), *(args or ("serving",))],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_serving_lists_every_revision_with_traffic(tmp_path: Path) -> None:
    result = _run(tmp_path, r"rev-a\t90\nrev-b\t10\nrev-c\t0\n")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "rev-a=90,rev-b=10\n"


def test_serving_skips_tag_only_entries(tmp_path: Path) -> None:
    result = _run(tmp_path, r"rev-a\t100\nrev-new\t\n")
    assert result.returncode == 0, result.stderr
    assert result.stdout == "rev-a=100\n"


def test_serving_prints_nothing_when_no_traffic(tmp_path: Path) -> None:
    result = _run(tmp_path, "")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


def test_serving_reads_the_traffic_of_the_named_service(tmp_path: Path) -> None:
    _run(tmp_path, r"rev-a\t100\n")
    (call,) = (tmp_path / "calls.log").read_text().splitlines()
    assert call.startswith("run services describe credit-scoring-api")
    assert "--region europe-central2" in call
    assert "--flatten=status.traffic" in call


def test_describe_error_fails(tmp_path: Path) -> None:
    result = _run(tmp_path, r"rev-a\t100\n", fail=True)
    assert result.returncode != 0
    assert result.stdout.strip() == ""


def test_unknown_command_prints_usage(tmp_path: Path) -> None:
    result = _run(tmp_path, "", "restore")
    assert result.returncode == 64
    assert "usage" in result.stderr


def test_missing_env_prints_usage(tmp_path: Path) -> None:
    bash = _bash()
    env = {k: v for k, v in os.environ.items() if k not in ENV}
    result = subprocess.run(
        [bash, SCRIPT.as_posix(), "serving"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 64
