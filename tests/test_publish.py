"""cs-publish-model against a fake gcloud and a stubbed registry export."""

from __future__ import annotations

import base64
import hashlib
import json
import sys
import tomllib
from pathlib import Path

import pytest

import publish
from artifact import load_bundle, save_bundle
from synthetic_artifact import build_synthetic_artifact

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Records argv as JSON lines in $FAKE_LOG; answers `describe` from
# $FAKE_REMOTE: a file holding the remote MD5, or absent for "not found".
# A download (`cp gs://... LOCAL`) copies $FAKE_REMOTE_BUNDLE.
FAKE_GCLOUD = """
import json, os, sys
args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\\n")
remote = os.environ["FAKE_REMOTE"]
if args[:3] == ["storage", "objects", "describe"]:
    if os.environ.get("FAKE_DENIED"):
        sys.stderr.write("ERROR: 403 Permission denied\\n")
        sys.exit(1)
    if not os.path.exists(remote):
        sys.stderr.write("ERROR: gs://b/7/pipeline.joblib not found: 404\\n")
        sys.exit(1)
    print(open(remote, encoding="utf-8").read())
if args[:2] == ["storage", "cp"] and args[2].startswith("gs://"):
    import shutil
    shutil.copyfile(os.environ["FAKE_REMOTE_BUNDLE"], args[3])
"""


@pytest.fixture(scope="module")
def bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("bundle") / "pipeline.joblib"
    build_synthetic_artifact(path)
    loaded = load_bundle(path)
    save_bundle(
        loaded.pipeline,
        loaded.groups,
        loaded.input_groups,
        {**loaded.metadata, "registry_version": "7"},
        path,
    )
    return path


@pytest.fixture
def fake(
    tmp_path: Path, bundle: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Path]:
    def _export(*, alias: str, dest: Path) -> Path:
        dest.write_bytes(bundle.read_bytes())
        return dest

    monkeypatch.setattr(publish, "export_champion", _export)
    script = tmp_path / "gcloud.py"
    script.write_text(FAKE_GCLOUD, encoding="utf-8")
    paths = {
        "script": script,
        "log": tmp_path / "calls.jsonl",
        "remote": tmp_path / "remote-md5",
        "version": tmp_path / "model-version",
    }
    paths["version"].write_text("1\n", encoding="utf-8")
    monkeypatch.setenv("FAKE_LOG", str(paths["log"]))
    monkeypatch.setenv("FAKE_REMOTE", str(paths["remote"]))
    return paths


def _publish(fake: dict[str, Path]) -> str:
    return publish.publish(
        bucket="b",
        version_file=fake["version"],
        gcloud=[sys.executable, str(fake["script"])],
    )


def _calls(fake: dict[str, Path]) -> list[list[str]]:
    if not fake["log"].exists():
        return []
    return [json.loads(line) for line in fake["log"].read_text().splitlines()]


def _md5(path: Path) -> str:
    return base64.b64encode(hashlib.md5(path.read_bytes()).digest()).decode()


def test_publish_uploads_a_new_version_and_bumps_the_file(
    fake: dict[str, Path],
) -> None:
    assert _publish(fake) == "7"
    uploads = [c for c in _calls(fake) if c[:2] == ["storage", "cp"]]
    assert len(uploads) == 1
    assert uploads[0][3] == "gs://b/7/pipeline.joblib"
    assert "--if-generation-match=0" in uploads[0]
    assert fake["version"].read_bytes() == b"7\n"


def test_publish_reads_the_raw_md5(fake: dict[str, Path]) -> None:
    _publish(fake)
    describe = _calls(fake)[0]
    assert describe[:4] == [
        "storage",
        "objects",
        "describe",
        "gs://b/7/pipeline.joblib",
    ]
    assert "--raw" in describe
    assert "--format=value(md5Hash)" in describe


def test_publish_skips_an_identical_object(fake: dict[str, Path], bundle: Path) -> None:
    fake["remote"].write_text(_md5(bundle), encoding="utf-8")
    assert _publish(fake) == "7"
    assert not [c for c in _calls(fake) if c[:2] == ["storage", "cp"]]
    assert fake["version"].read_bytes() == b"7\n"


def test_publish_stops_on_a_describe_error_other_than_not_found(
    fake: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_DENIED", "1")
    with pytest.raises(SystemExit):
        _publish(fake)
    assert not [c for c in _calls(fake) if c[:2] == ["storage", "cp"]]
    assert fake["version"].read_text() == "1\n"


def test_publish_without_gcloud_explains_the_install(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(publish.shutil, "which", lambda _name: None)
    with pytest.raises(SystemExit, match="gcloud"):
        publish.publish(version_file=tmp_path / "model-version")


def test_cs_publish_model_is_a_script() -> None:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text("utf-8"))
    assert pyproject["project"]["scripts"]["cs-publish-model"] == "publish:cli"


def test_default_version_file_is_the_one_cd_reads() -> None:
    assert publish.VERSION_FILE == PROJECT_ROOT / "deploy" / "model-version"


def _resaved(bundle: Path, dest: Path, **metadata: str) -> Path:
    """The same model under other bytes, as a re-serialisation produces."""
    loaded = load_bundle(bundle)
    save_bundle(
        loaded.pipeline,
        loaded.groups,
        loaded.input_groups,
        {**loaded.metadata, "resaved": "yes", **metadata},
        dest,
    )
    return dest


def test_publish_accepts_the_same_registry_version_under_other_bytes(
    fake: dict[str, Path], bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _resaved(bundle, tmp_path / "remote.joblib")
    assert _md5(remote) != _md5(bundle)
    fake["remote"].write_text(_md5(remote), encoding="utf-8")
    monkeypatch.setenv("FAKE_REMOTE_BUNDLE", str(remote))

    assert _publish(fake) == "7"
    uploads = [c for c in _calls(fake) if c[:2] == ["storage", "cp"]]
    assert [c[2] for c in uploads] == ["gs://b/7/pipeline.joblib"]
    assert fake["version"].read_bytes() == b"7\n"


def test_publish_refuses_another_run_under_the_same_version(
    fake: dict[str, Path], bundle: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = _resaved(bundle, tmp_path / "remote.joblib", registry_run_id="other")
    fake["remote"].write_text(_md5(remote), encoding="utf-8")
    monkeypatch.setenv("FAKE_REMOTE_BUNDLE", str(remote))

    with pytest.raises(SystemExit, match="another model"):
        _publish(fake)
    uploads = [c for c in _calls(fake) if c[:2] == ["storage", "cp"]]
    assert [c[2] for c in uploads] == ["gs://b/7/pipeline.joblib"]
    assert fake["version"].read_text() == "1\n"
