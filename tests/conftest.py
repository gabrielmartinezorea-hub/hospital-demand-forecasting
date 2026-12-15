"""Portable pytest configuration for the hospital-demand-forecasting repository."""

from __future__ import annotations

import sys
from pathlib import Path
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the absolute path to the repository root."""
    return REPO_ROOT
