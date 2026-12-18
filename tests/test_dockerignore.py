"""The build context: what `.dockerignore` keeps out, and why it may."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCKERIGNORE = PROJECT_ROOT / ".dockerignore"
DOCKERFILE = PROJECT_ROOT / "Dockerfile"


def _patterns() -> set[str]:
    lines = DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
    return {line.strip() for line in lines if line.strip() and not line.startswith("#")}


def test_build_context_excludes_models_and_secrets() -> None:
    assert {"models/", "deploy/k8s/overlays/*/secret.env", ".env"} <= _patterns()


def test_build_context_excludes_tls_material() -> None:
    assert {
        "deploy/k8s/tls/",
        "deploy/k8s/overlays/*/tls.crt",
        "deploy/k8s/overlays/*/tls.key",
    } <= _patterns()


def test_build_context_excludes_nested_caches_and_scratch() -> None:
    """A bare `__pycache__/` matches only at the context root."""
    assert {"**/__pycache__/", "**/*.pyc", ".superpowers/", "build/"} <= _patterns()


def test_no_dockerfile_stage_copies_models() -> None:
    """Excluding `models/` is safe only while no stage copies it."""
    copies = [
        line
        for line in DOCKERFILE.read_text(encoding="utf-8").splitlines()
        if line.lstrip().upper().startswith("COPY")
    ]
    assert copies
    assert [line for line in copies if "models" in line] == []


STALE_CLAIMS = ("must enter the image", "enters the image", "copied in", "by COPY")


def test_no_file_claims_the_model_is_in_the_image() -> None:
    """The model is mounted at run time; these phrases described a baked-in one."""
    files = [DOCKERIGNORE, *PROJECT_ROOT.glob("src/**/*.py")]
    files += [
        p for p in PROJECT_ROOT.glob("tests/**/*.py") if p.name != Path(__file__).name
    ]
    found = [
        f"{path.relative_to(PROJECT_ROOT).as_posix()}: {claim}"
        for path in files
        for claim in STALE_CLAIMS
        if claim in path.read_text(encoding="utf-8")
    ]
    assert found == []
