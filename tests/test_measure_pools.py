"""scripts/measure_pools.py on a workload small enough for the suite."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_measure_pools_reports_every_arm_for_both_workloads(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Spawned pool workers re-import the script by name, through sys.path.
    monkeypatch.syspath_prepend(str(SCRIPTS))
    measure_pools = importlib.import_module("measure_pools")

    timings = measure_pools.main(
        ["--images", "8", "--files", "3", "--latency", "0.05", "--workers", "2"]
    )

    assert {(t.workload, t.arm) for t in timings} == {
        (workload, arm)
        for workload in ("cpu", "io")
        for arm in ("sequential", "threads", "processes")
    }
    assert all(t.seconds > 0 for t in timings)
    io_seconds = {t.arm: t.seconds for t in timings if t.workload == "io"}
    assert io_seconds["sequential"] >= 3 * 0.05
    assert io_seconds["threads"] < io_seconds["sequential"]
    printed = capsys.readouterr().out
    assert "workload" in printed and "processes" in printed
