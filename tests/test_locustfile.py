"""The load profile's HTTP client settings."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys

import pytest

from config import PROJECT_ROOT

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("locust") is None, reason="locust not installed"
)

# Importing locust monkey-patches the interpreter, so the probe runs in a child.
_PROBE = """
from locust.env import Environment
from locustfile import ScoringUser

ScoringUser.host = "https://credit-dev.localtest.me"
user = ScoringUser(Environment())
print(repr(user.client.verify))
"""


def _client_verify(ca_bundle: str | None) -> str:
    env = {k: v for k, v in os.environ.items() if k != "REQUESTS_CA_BUNDLE"}
    if ca_bundle is not None:
        env["REQUESTS_CA_BUNDLE"] = ca_bundle
    env["PYTHONPATH"] = os.pathsep.join(
        [str(PROJECT_ROOT / "tests" / "load"), str(PROJECT_ROOT / "src")]
    )
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        capture_output=True,
        text=True,
        env=env,
        cwd=PROJECT_ROOT,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout.strip().splitlines()[-1]


def test_scoring_user_verifies_against_requests_ca_bundle() -> None:
    assert _client_verify("deploy/k8s/tls/ca.crt") == "'deploy/k8s/tls/ca.crt'"


def test_scoring_user_keeps_default_verification_without_a_bundle() -> None:
    assert _client_verify(None) == "True"
