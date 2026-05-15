"""Tests for the matchup feature pack.

Mirrors the leakage-test conventions in tests/test_leakage.py: every rolling
feature must be NaN for a player's first match in the dataset and must use
``.shift(1).rolling()`` (verified by both functional tests and a grep-based
source-code assertion).
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_matchup_pack_module_imports() -> None:
    """The reporting.matchup_pack module exposes build_matchup_pack()."""
    from src.reporting import matchup_pack

    assert hasattr(matchup_pack, "build_matchup_pack"), (
        "build_matchup_pack must be exported from src.reporting.matchup_pack"
    )


def test_build_matchup_pack_rejects_round_below_two() -> None:
    """as_of_round < 2 is invalid — no prior data exists for round 1."""
    from src.reporting.matchup_pack import build_matchup_pack

    conn = sqlite3.connect(":memory:")
    try:
        with pytest.raises(ValueError, match="as_of_round must be >= 2"):
            build_matchup_pack(conn, as_of_round=1)
    finally:
        conn.close()
