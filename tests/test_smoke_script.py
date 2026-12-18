"""deploy/k8s/smoke.sh run against a curl stub that records its arguments."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SMOKE = PROJECT_ROOT / "deploy" / "k8s" / "smoke.sh"
BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(
    BASH is None or "system32" in BASH.lower(),
    reason="needs a POSIX bash (Git Bash on Windows), not the WSL launcher",
)

# One line per call in $CALLS. The redirect probe answers with $STUB_REDIRECT.
CURL_STUB = """#!/usr/bin/env bash
echo "$*" >> "$CALLS"
case "$*" in
  *"redirect_url"*) printf '%s' "${STUB_REDIRECT:-308 https://h.test/health}" ;;
  *"/score"*) printf '{"probability":0.1}\\n200' ;;
  *) printf '{"status":"ok"}' ;;
esac
"""


def _smoke(
    tmp_path: Path, *args: str, redirect: str | None = None, cacert: str = ""
) -> tuple[int, str, list[str]]:
    stubs = tmp_path / "bin"
    stubs.mkdir()
    curl = stubs / "curl"
    curl.write_text(CURL_STUB, encoding="utf-8", newline="\n")
    curl.chmod(0o755)
    calls = tmp_path / "calls.txt"
    calls.touch()
    env = dict(os.environ)
    env["PATH"] = f"{stubs.as_posix()}{os.pathsep}{env['PATH']}"
    env["CALLS"] = calls.as_posix()
    env["SMOKE_TIMEOUT"] = "5"
    env.pop("SMOKE_CACERT", None)
    if cacert:
        env["SMOKE_CACERT"] = cacert
    if redirect is not None:
        env["STUB_REDIRECT"] = redirect
    result = subprocess.run(
        [str(BASH), SMOKE.as_posix(), *args],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )
    lines = calls.read_text(encoding="utf-8").splitlines()
    return result.returncode, result.stdout + result.stderr, lines


def test_smoke_resolves_the_https_port(tmp_path: Path) -> None:
    rc, output, calls = _smoke(
        tmp_path, "https://h.test", "h.test", cacert="/tmp/ca.crt"
    )
    assert rc == 0, output
    https_calls = [c for c in calls if "https://h.test" in c]
    assert https_calls
    for call in https_calls:
        assert "--resolve h.test:443:127.0.0.1" in call
        assert "--cacert /tmp/ca.crt" in call


def test_smoke_checks_the_http_redirect_with_a_host(tmp_path: Path) -> None:
    rc, output, calls = _smoke(tmp_path, "https://h.test", "h.test")
    assert rc == 0, output
    redirects = [c for c in calls if "http://h.test/health" in c]
    assert len(redirects) == 1
    assert "--resolve h.test:80:127.0.0.1" in redirects[0]


def test_smoke_fails_when_http_does_not_redirect(tmp_path: Path) -> None:
    rc, output, _ = _smoke(tmp_path, "https://h.test", "h.test", redirect="200 ")
    assert rc != 0
    assert "redirect" in output


def test_smoke_without_host_adds_no_redirect_check(tmp_path: Path) -> None:
    """The CD job smoke-tests Cloud Run's public URL this way."""
    rc, output, calls = _smoke(tmp_path, "https://svc.a.run.app")
    assert rc == 0, output
    assert calls
    assert not [c for c in calls if "http://" in c]
    assert not [c for c in calls if "--cacert" in c or "--resolve" in c]


def test_smoke_over_plain_http_resolves_port_80(tmp_path: Path) -> None:
    rc, output, calls = _smoke(tmp_path, "http://h.test", "h.test")
    assert rc == 0, output
    assert all("--resolve h.test:80:127.0.0.1" in c for c in calls)
