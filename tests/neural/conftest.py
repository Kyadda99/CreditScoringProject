"""Collection rules for the neural-network tests.

The stack jobs install without the `nn` group, and pytest imports every test
module before `-m integration` filters them, so without torch these modules
would fail at collection and abort the run.
"""

from __future__ import annotations

try:
    import torch  # noqa: F401
except ImportError:
    collect_ignore_glob = ["test_*.py"]
