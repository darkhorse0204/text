from __future__ import annotations

from pathlib import Path

import pytest

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture
def tiny_hc3_path() -> Path:
    return EXAMPLES_DIR / "tiny_hc3.jsonl"
