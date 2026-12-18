"""LoggedTimingMixin: a class-named logger and a timing context manager."""

from __future__ import annotations

import logging
import re

import pytest

from data_loader import DataLoader
from mixins import LoggedTimingMixin
from trainer import ModelTrainer


class _Worker(LoggedTimingMixin):
    pass


def test_timed_logs_elapsed_seconds(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        with _Worker().timed("fit"):
            pass
    messages = [r.getMessage() for r in caplog.records]
    assert any(re.fullmatch(r"fit took \d+\.\d\d s", m) for m in messages), messages


def test_timed_logs_when_the_block_raises(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO), pytest.raises(ValueError):
        with _Worker().timed("load"):
            raise ValueError("boom")
    assert any(r.getMessage().startswith("load took ") for r in caplog.records)


def test_logger_is_named_after_the_class() -> None:
    assert _Worker().logger.name == f"{__name__}._Worker"
    assert DataLoader().logger.name == "data_loader.DataLoader"


def test_mixin_is_used_by_two_project_classes() -> None:
    assert LoggedTimingMixin in DataLoader.__mro__
    assert LoggedTimingMixin in ModelTrainer.__mro__


def test_mro_order() -> None:
    assert ModelTrainer.__mro__ == (ModelTrainer, LoggedTimingMixin, object)
    assert DataLoader.__mro__ == (DataLoader, LoggedTimingMixin, object)


@pytest.mark.parametrize("cls", [DataLoader, ModelTrainer])
def test_each_composed_class_documents_its_mro(cls: type) -> None:
    doc = cls.__doc__ or ""
    assert f"MRO: {cls.__name__} -> LoggedTimingMixin -> object" in doc
