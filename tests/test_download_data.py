"""The shared kagglehub wrapper: routing, cache location, credential hint."""

from __future__ import annotations

import hashlib
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import download_data
from download_data import kaggle_download


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, str]]:
    seen: list[tuple[str, str, str]] = []
    fake = SimpleNamespace(
        dataset_download=lambda handle, path: seen.append(("dataset", handle, path))
        or "dataset.csv",
        competition_download=lambda handle, path: seen.append(
            ("competition", handle, path)
        )
        or "competition.csv",
    )
    monkeypatch.setitem(sys.modules, "kagglehub", fake)
    monkeypatch.setattr(download_data, "load_dotenv", lambda *a, **k: None)
    # The code under test writes os.environ; a copy keeps that out of later tests.
    environ = {k: v for k, v in os.environ.items() if k != "KAGGLEHUB_CACHE"}
    monkeypatch.setattr(os, "environ", environ)
    return seen


def test_dataset_and_competition_are_routed(calls: list[tuple[str, str, str]]) -> None:
    assert kaggle_download("owner/set", "a.csv") == Path("dataset.csv")
    assert kaggle_download("comp", "b.csv", competition=True) == Path("competition.csv")
    assert calls == [
        ("dataset", "owner/set", "a.csv"),
        ("competition", "comp", "b.csv"),
    ]


def test_cache_dir_becomes_the_default_cache(
    calls: list[tuple[str, str, str]], tmp_path: Path
) -> None:
    kaggle_download("owner/set", "a.csv", cache_dir=tmp_path)
    assert os.environ["KAGGLEHUB_CACHE"] == str(tmp_path)


def test_a_cache_set_in_dotenv_wins(
    calls: list[tuple[str, str, str]],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        download_data,
        "load_dotenv",
        lambda *a, **k: monkeypatch.setenv("KAGGLEHUB_CACHE", "from-dotenv"),
    )
    kaggle_download("owner/set", "a.csv", cache_dir=tmp_path)
    assert os.environ["KAGGLEHUB_CACHE"] == "from-dotenv"


def test_no_cache_dir_leaves_the_cache_alone(
    calls: list[tuple[str, str, str]],
) -> None:
    kaggle_download("owner/set", "a.csv")
    assert "KAGGLEHUB_CACHE" not in os.environ


def test_failure_exits_with_every_credential_option(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def _fail(handle: str, path: str) -> str:
        raise RuntimeError("403")

    monkeypatch.setitem(
        sys.modules, "kagglehub", SimpleNamespace(dataset_download=_fail)
    )
    monkeypatch.setattr(download_data, "load_dotenv", lambda *a, **k: None)
    with caplog.at_level(logging.ERROR), pytest.raises(SystemExit):
        kaggle_download("owner/set", "a.csv", hint="Extra advice.")
    text = caplog.text
    for option in (
        "KAGGLE_API_TOKEN",
        "KAGGLE_USERNAME",
        "kaggle.json",
        "Extra advice.",
    ):
        assert option in text


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    data = b"x" * 3_000_000
    path.write_bytes(data)
    assert download_data.sha256_file(path, chunk=1024) == (
        hashlib.sha256(data).hexdigest()
    )


def test_verify_sha256_raises_on_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "f.bin"
    path.write_bytes(b"abc")
    download_data.verify_sha256(path, hashlib.sha256(b"abc").hexdigest())
    with pytest.raises(ValueError, match="f.bin: expected sha256 0+, got"):
        download_data.verify_sha256(path, "0" * 64)


@pytest.fixture
def competition_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, bytes]:
    data = b"SK_ID_CURR,TARGET\n1,0\n"
    cached = tmp_path / "cache" / "application_train.csv"
    cached.parent.mkdir()
    cached.write_bytes(data)
    dest_dir = tmp_path / "raw"
    monkeypatch.setattr(download_data, "DEST_DIR", dest_dir)
    monkeypatch.setattr(download_data, "DEST", dest_dir / "application_train.csv")
    monkeypatch.setattr(
        download_data, "kaggle_download", lambda *args, **kwargs: cached
    )
    return dest_dir / "application_train.csv", data


def test_download_places_a_file_with_the_pinned_hash(
    competition_file: tuple[Path, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    dest, data = competition_file
    monkeypatch.setattr(
        download_data, "APPLICATION_TRAIN_SHA256", hashlib.sha256(data).hexdigest()
    )
    assert download_data.download() == dest
    assert dest.read_bytes() == data


def test_download_rejects_a_file_with_the_wrong_hash(
    competition_file: tuple[Path, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    dest, _data = competition_file
    monkeypatch.setattr(download_data, "APPLICATION_TRAIN_SHA256", "0" * 64)
    with pytest.raises(SystemExit):
        download_data.download()
    assert not dest.exists()
    assert list(dest.parent.iterdir()) == []


def test_existing_file_with_wrong_hash_is_not_taken_as_ready(
    competition_file: tuple[Path, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    dest, _data = competition_file
    dest.parent.mkdir()
    dest.write_bytes(b"truncated")
    monkeypatch.setattr(download_data, "APPLICATION_TRAIN_SHA256", "0" * 64)
    with pytest.raises(SystemExit):
        download_data.download()


def test_existing_file_with_the_pinned_hash_is_not_downloaded_again(
    competition_file: tuple[Path, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    dest, _data = competition_file
    dest.parent.mkdir()
    dest.write_bytes(b"ready")
    monkeypatch.setattr(
        download_data,
        "APPLICATION_TRAIN_SHA256",
        hashlib.sha256(b"ready").hexdigest(),
    )

    def _no_download(*_args: object, **_kwargs: object) -> Path:
        raise AssertionError("downloaded again")

    monkeypatch.setattr(download_data, "kaggle_download", _no_download)
    assert download_data.download() == dest
