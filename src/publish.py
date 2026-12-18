"""Publish the champion bundle to Cloud Storage and select it for CD.

Exports the registry's `@production` version, uploads it to
`gs://<bucket>/<version>/pipeline.joblib` unless that object already holds the
same registry version, and writes the version to `deploy/model-version`, the file CD
deploys from. Committing that file is left to the user.

Runs on the machine that holds the MLflow registry, with the gcloud CLI
signed in (`gcloud auth login`).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
from collections.abc import Sequence
from pathlib import Path

from artifact import ARTIFACT_FILENAME, load_bundle
from config import PROJECT_ROOT
from registry import PRODUCTION_ALIAS, export_champion

logger = logging.getLogger(__name__)

VERSION_FILE = PROJECT_ROOT / "deploy" / "model-version"
DEFAULT_BUCKET = "credit-scorring-cs-models"

INSTALL_HINT = (
    "gcloud not found. Install the Google Cloud SDK "
    "(winget install Google.CloudSDK), then run `gcloud auth login`."
)


def _md5_base64(path: Path) -> str:
    """MD5 of the file in the base64 form Cloud Storage reports."""
    return base64.b64encode(hashlib.md5(path.read_bytes()).digest()).decode()


def _remote_md5(gcloud: Sequence[str], url: str) -> str | None:
    """MD5 of an object, or `None` when it does not exist.

    Raises:
        SystemExit: On any describe failure other than "not found".
    """
    result = subprocess.run(
        [
            *gcloud,
            "storage",
            "objects",
            "describe",
            url,
            "--raw",
            "--format=value(md5Hash)",
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return result.stdout.strip()
    if "404" in result.stderr or "not found" in result.stderr.lower():
        return None
    raise SystemExit(f"Could not check {url}:\n{result.stderr.strip()}")


IDENTITY_KEYS = ("registry_model", "registry_version", "registry_run_id")


def _identity(metadata: dict[str, object]) -> tuple[str, ...]:
    """The registry entry a bundle was exported from."""
    return tuple(str(metadata.get(key)) for key in IDENTITY_KEYS)


def _download(gcloud: Sequence[str], url: str, folder: Path) -> dict[str, object]:
    """Fetch the object and return its bundle metadata."""
    local = folder / "remote.joblib"
    subprocess.run([*gcloud, "storage", "cp", url, str(local)], check=True)
    return load_bundle(local).metadata


def publish(
    bucket: str = DEFAULT_BUCKET,
    version_file: Path = VERSION_FILE,
    gcloud: Sequence[str] | None = None,
    alias: str = PRODUCTION_ALIAS,
) -> str:
    """Upload the aliased registry version and point `version_file` at it.

    Args:
        bucket: Model bucket CD mounts.
        version_file: File holding the version CD deploys.
        gcloud: Command prefix for the gcloud CLI; found on PATH by default.
        alias: Registry alias to publish.

    Returns:
        The published registry version.

    Raises:
        SystemExit: When gcloud is missing, the object holds another
            registry entry, or Cloud Storage cannot be checked. `version_file` is then
            left unchanged.
    """
    if gcloud is None:
        found = shutil.which("gcloud")
        if found is None:
            raise SystemExit(INSTALL_HINT)
        gcloud = [found]

    with tempfile.TemporaryDirectory() as tmp:
        path = export_champion(alias=alias, dest=Path(tmp) / ARTIFACT_FILENAME)
        metadata = load_bundle(path).metadata
        version = str(metadata["registry_version"])
        url = f"gs://{bucket}/{version}/{ARTIFACT_FILENAME}"

        remote = _remote_md5(gcloud, url)
        if remote is None:
            logger.info("Uploading version %s to %s", version, url)
            subprocess.run(
                [*gcloud, "storage", "cp", str(path), url, "--if-generation-match=0"],
                check=True,
            )
        elif remote == _md5_base64(path):
            logger.info("%s already holds this bundle; not uploading.", url)
        elif _identity(_download(gcloud, url, Path(tmp))) == _identity(metadata):
            # Re-serialising the same model under newer libraries changes bytes.
            logger.info("%s holds this registry version; not uploading.", url)
        else:
            raise SystemExit(
                f"{url} holds another model under version {version}. Registry "
                "versions are immutable, so this needs a look before anything "
                "is replaced."
            )

    version_file.write_text(f"{version}\n", encoding="utf-8", newline="\n")
    logger.info("%s now selects version %s; commit it.", version_file, version)
    return version


def cli() -> None:
    """Entry point for `uv run cs-publish-model`."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--bucket",
        default=os.environ.get("CS_MODEL_BUCKET", DEFAULT_BUCKET),
        help="model bucket (default: $CS_MODEL_BUCKET or %(default)s)",
    )
    parser.add_argument("--alias", default=PRODUCTION_ALIAS)
    args = parser.parse_args()
    publish(bucket=args.bucket, alias=args.alias)
