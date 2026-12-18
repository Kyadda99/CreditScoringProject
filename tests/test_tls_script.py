"""deploy/k8s/tls.sh run against a copy of deploy/k8s with the real openssl."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which("bash")

pytestmark = pytest.mark.skipif(
    BASH is None or "system32" in BASH.lower() or shutil.which("openssl") is None,
    reason="needs a POSIX bash (Git Bash on Windows) and openssl",
)


def _k8s_copy(tmp_path: Path) -> Path:
    k8s = tmp_path / "k8s"
    (k8s / "overlays" / "dev").mkdir(parents=True)
    shutil.copy2(PROJECT_ROOT / "deploy" / "k8s" / "tls.sh", k8s / "tls.sh")
    return k8s


def _tls(k8s: Path, overlay: str = "dev") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(BASH), (k8s / "tls.sh").as_posix(), overlay],
        capture_output=True,
        text=True,
        timeout=60,
    )


def _openssl(*args: str) -> str:
    result = subprocess.run(
        ["openssl", *args], capture_output=True, text=True, check=True
    )
    return result.stdout + result.stderr


def test_tls_script_issues_a_cert_for_both_hosts(tmp_path: Path) -> None:
    k8s = _k8s_copy(tmp_path)
    result = _tls(k8s)
    assert result.returncode == 0, result.stderr

    leaf = k8s / "overlays" / "dev" / "tls.crt"
    sans = _openssl("x509", "-in", str(leaf), "-noout", "-ext", "subjectAltName")
    assert "DNS:credit-dev.localtest.me" in sans
    assert "DNS:nn-dev.localtest.me" in sans
    assert (k8s / "overlays" / "dev" / "tls.key").exists()

    ca = k8s / "tls" / "ca.crt"
    verified = _openssl("verify", "-CAfile", str(ca), str(leaf))
    assert verified.strip().endswith("OK")


def test_tls_ca_is_limited_to_localtest_me(tmp_path: Path) -> None:
    k8s = _k8s_copy(tmp_path)
    assert _tls(k8s).returncode == 0
    ca = k8s / "tls" / "ca.crt"
    constraints = _openssl("x509", "-in", str(ca), "-noout", "-ext", "nameConstraints")
    assert "DNS:localtest.me" in constraints


def test_tls_script_keeps_existing_files(tmp_path: Path) -> None:
    k8s = _k8s_copy(tmp_path)
    assert _tls(k8s).returncode == 0
    ca = (k8s / "tls" / "ca.crt").read_bytes()
    leaf = (k8s / "overlays" / "dev" / "tls.crt").read_bytes()

    assert _tls(k8s).returncode == 0
    assert (k8s / "tls" / "ca.crt").read_bytes() == ca
    assert (k8s / "overlays" / "dev" / "tls.crt").read_bytes() == leaf


def test_tls_script_reissues_a_leaf_the_ca_does_not_sign(tmp_path: Path) -> None:
    k8s = _k8s_copy(tmp_path)
    assert _tls(k8s).returncode == 0
    shutil.rmtree(k8s / "tls")

    assert _tls(k8s).returncode == 0
    verified = _openssl(
        "verify",
        "-CAfile",
        str(k8s / "tls" / "ca.crt"),
        str(k8s / "overlays" / "dev" / "tls.crt"),
    )
    assert verified.strip().endswith("OK")


def test_tls_script_rejects_an_unknown_overlay(tmp_path: Path) -> None:
    k8s = _k8s_copy(tmp_path)
    result = _tls(k8s, "staging")
    assert result.returncode != 0
    assert not (k8s / "tls").exists()
