"""Cross-cutting behaviour shared by the training-side classes."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager


class LoggedTimingMixin:
    """A logger named after the concrete class, and a timing context manager.

    Stateless and without `__init__`, so it composes with any base. Each
    class that uses it states its MRO in its own docstring; an attribute the
    class defines itself wins over the mixin's.
    """

    @property
    def logger(self) -> logging.Logger:
        """Logger `<module>.<class>`, a child of the module's own logger."""
        cls = type(self)
        return logging.getLogger(f"{cls.__module__}.{cls.__qualname__}")

    @contextmanager
    def timed(self, label: str) -> Iterator[None]:
        """Log how long the block took, also when it raises.

        Args:
            label: What the block does, first word of the log line.

        Yields:
            Nothing; the block runs inside.
        """
        started = time.perf_counter()
        try:
            yield
        finally:
            self.logger.info("%s took %.2f s", label, time.perf_counter() - started)
