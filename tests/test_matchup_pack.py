"""Tests for the matchup feature pack.

Mirrors leakage conventions in ``tests/test_leakage.py``: every rolling
feature must be NaN for a player's first match and every ``.rolling()`` in
``src/reporting/matchup_pack.py`` must be lexically preceded by ``.shift(1)``
on the same line.
"""

from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DB_PATH = ROOT / "data" / "nrl_data.db"


@pytest.fixture(scope="module")
def conn():
    if not DB_PATH.exists():
        pytest.skip(f"DB not present at {DB_PATH}")
    c = sqlite3.connect(str(DB_PATH))
    try:
        yield c
    finally:
        c.close()


# ---------------------------------------------------------------------------
# Task 1 acceptance tests


def test_matchup_pack_module_imports() -> None:
    from src.reporting import matchup_pack

    assert hasattr(matchup_pack, "build_matchup_pack")


def test_build_matchup_pack_rejects_round_below_two() -> None:
    from src.reporting.matchup_pack import build_matchup_pack

    c = sqlite3.connect(":memory:")
    try:
        with pytest.raises(ValueError, match="as_of_round must be >= 2"):
            build_matchup_pack(c, as_of_round=1)
    finally:
        c.close()


# ---------------------------------------------------------------------------
# Tier 1-5 integration tests against real DB


def test_pack_builds_for_round_11(conn) -> None:
    """build_matchup_pack(11) returns >= 2,000 rows × >= 30 cols."""
    from src.reporting.matchup_pack import build_matchup_pack

    pack = build_matchup_pack(conn, as_of_round=11)
    assert len(pack) >= 2000, f"expected >=2000 rows, got {len(pack)}"
    assert pack.shape[1] >= 30, f"expected >=30 cols, got {pack.shape[1]}"
    assert "match_id" in pack.columns and "player_id" in pack.columns


def test_round_1_rows_have_nan_rolling_features(conn) -> None:
    """R1 rows must have NaN for rolling team features (no prior history)."""
    from src.reporting.matchup_pack import build_matchup_pack

    pack = build_matchup_pack(conn, as_of_round=11)
    r1 = pack[pack["round_number"] == 1]
    assert len(r1) > 0
    assert r1["team_tries_per_game"].isna().all(), (
        "R1 team_tries_per_game must be all NaN — no prior matches"
    )
    assert r1["player_try_rate_per_game"].isna().all(), (
        "R1 player_try_rate_per_game must be all NaN — first match"
    )


def test_late_round_rolling_features_are_populated(conn) -> None:
    """By R10, well-played teams should have populated rolling features."""
    from src.reporting.matchup_pack import build_matchup_pack

    pack = build_matchup_pack(conn, as_of_round=11)
    r10 = pack[pack["round_number"] == 10]
    assert len(r10) > 0
    coverage = r10["team_tries_per_game"].notna().mean()
    assert coverage > 0.9, f"R10 team_tries_per_game coverage {coverage:.2%} — expected >90%"


def test_expected_match_total_tries_in_realistic_range(conn) -> None:
    """expected_match_total_tries should mostly land 5-12 in NRL."""
    from src.reporting.matchup_pack import build_matchup_pack

    pack = build_matchup_pack(conn, as_of_round=11)
    r10 = pack[pack["round_number"] == 10]
    et = r10["expected_match_total_tries"].dropna()
    assert (et.between(3.0, 14.0).mean()) > 0.8, (
        f"expected_match_total_tries out of realistic range — sample: {et.describe()}"
    )


def test_blowout_risk_flag_is_categorical_with_expected_levels(conn) -> None:
    from src.reporting.matchup_pack import build_matchup_pack

    pack = build_matchup_pack(conn, as_of_round=11)
    flags = pack["blowout_risk_flag"].dropna().unique().tolist()
    assert set(flags).issubset({"LOW", "MED", "HIGH"}), (
        f"unexpected blowout_risk_flag values: {flags}"
    )


def test_pack_contains_starting_17_per_team(conn) -> None:
    """Every match should have ~34 starting players (17 per team)."""
    from src.reporting.matchup_pack import build_matchup_pack

    pack = build_matchup_pack(conn, as_of_round=11)
    counts = pack.groupby("match_id").size()
    # Allow some matches to have fewer if late changes; majority must be 30-40.
    in_range = counts.between(28, 40).mean()
    assert in_range > 0.85, (
        f"only {in_range:.2%} matches have 28-40 starters; sample counts: {counts.describe()}"
    )


# ---------------------------------------------------------------------------
# Leakage discipline: source-code grep test


def test_every_rolling_call_is_shift1_preceded() -> None:
    """Grep src/reporting/matchup_pack.py — every `.rolling(` must be lexically
    preceded by `.shift(1)` somewhere on the same line OR via the _shift_rolling_
    helper. This catches the class of bug that invalidated Sprint 3A/3B (per
    project memory in MEMORY.md)."""
    src = (ROOT / "src" / "reporting" / "matchup_pack.py").read_text()
    rolling_lines = [
        (i + 1, line) for i, line in enumerate(src.splitlines()) if ".rolling(" in line
    ]
    assert rolling_lines, "expected at least one .rolling() call in matchup_pack.py"
    offenders = []
    helper_pattern = re.compile(r"_shift_rolling_(mean|sum)")
    for lineno, line in rolling_lines:
        stripped = line.lstrip()
        # Skip pure-comment lines and docstrings.
        if stripped.startswith("#") or stripped.startswith('"""') or stripped.startswith("'''"):
            continue
        if ".shift(1)" in line:
            continue
        if helper_pattern.search(line):
            continue
        # Allow the helper definition itself.
        if "def _shift_rolling_" in line:
            continue
        offenders.append((lineno, line.strip()))
    assert not offenders, (
        "every .rolling() in matchup_pack.py must be paired with .shift(1) on "
        f"the same line (or via _shift_rolling_*). Offenders:\n"
        + "\n".join(f"  L{ln}: {ln_text}" for ln, ln_text in offenders)
    )


def test_first_match_player_features_are_nan(conn) -> None:
    """For each player's actual first appearance, rolling features must be NaN."""
    from src.reporting.matchup_pack import _compute_player_features

    ps = pd.read_sql_query(
        """
        SELECT ps.match_id, ps.player_id, ps.squad_id, ps.position,
               ps.jumper_number, ps.side, ps.tries, ps.try_assists,
               ps.line_breaks, ps.tackle_breaks, ps.run_metres,
               ps.kicks_general_play, ps.runs_dummy_half,
               m.round_number, m.home_squad_id, m.local_start_time,
               ps.opponent_squad_id
        FROM player_stats_2026 ps
        JOIN matches_2026 m ON ps.match_id = m.match_id
        WHERE m.round_number < 11
        """,
        conn,
    )
    matches = pd.read_sql_query(
        "SELECT match_id, round_number, home_squad_id, away_squad_id FROM matches_2026 WHERE round_number < 11",
        conn,
    )
    pf = _compute_player_features(ps, matches)
    # For each player, their earliest match should have NaN rolling features.
    first_rows = pf.sort_values(["player_id", "round_number", "match_id"]).groupby("player_id").head(1)
    assert first_rows["player_try_rate_per_game"].isna().all(), (
        "first appearance must have NaN player_try_rate_per_game"
    )
