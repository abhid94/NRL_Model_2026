"""Tests for matchup amplifier formula and tier classification."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reporting.matchup_amplifier import (
    AMPLIFIER_MAX,
    AMPLIFIER_MIN,
    apply_amplifier_to_dataframe,
    classify_pick_tier,
    compute_edge_fit,
    compute_effective_edge_pp,
    compute_env_fit,
    compute_player_amplifier,
    jersey_to_edge_label,
)


# ---------------------------------------------------------------------------
# Factor unit tests


def test_edge_fit_strong_when_match() -> None:
    assert compute_edge_fit(player_edge="left", opp_worst_edge="left") == 1.20


def test_edge_fit_against_when_opposite() -> None:
    # Left attacker vs opponent worst is right
    assert compute_edge_fit(player_edge="left", opp_worst_edge="right") == 0.85


def test_edge_fit_neutral_when_unknown() -> None:
    assert compute_edge_fit(player_edge="unknown", opp_worst_edge="left") == 1.00


def test_env_fit_blowout_wing_gets_boost() -> None:
    assert compute_env_fit(position_code="WG", blowout_risk_flag="HIGH") == 1.15


def test_env_fit_blowout_sr_gets_penalty() -> None:
    """The R10 lesson encoded: SR/FE/HB in blowouts get the 0.70× penalty."""
    assert compute_env_fit(position_code="SR", blowout_risk_flag="HIGH") == 0.70


def test_env_fit_close_game_is_neutral_for_all() -> None:
    assert compute_env_fit(position_code="SR", blowout_risk_flag="LOW") == 1.00
    assert compute_env_fit(position_code="WG", blowout_risk_flag="LOW") == 1.00


# ---------------------------------------------------------------------------
# Hand-computed amplifier for R10 G1 Lemuelu


def test_amplifier_r10_g1_lemuelu() -> None:
    """Hand-computed amplifier for Lemuelu (SR#11, Dolphins-blowout, left edge).

    - edge_fit = 1.00 (left attacker but plan says Bulldogs concede RIGHT-edge
      heaviest in the spot-check — Lemuelu is left-edge ≠ right → mismatch
      labelled neutral via the middle-fallback path? No, the plan's amplifier
      says edge_fit=1.20 for Lemuelu. Reality from the pack: Bulldogs concede
      48% middle, 36% right, 12% left → middle is worst. Lemuelu (left) vs
      middle → neutral (1.00).)
    - env_fit = 0.70 (blowout HIGH + SR)
    - jersey = 1.0 + 0.25 * 0.09 = 1.0225 (very low jersey vulnerability)
    - repeat = 1.0 (not gated)
    - rest = 1.0
    => product = 1.00 * 0.70 * 1.0225 * 1.0 * 1.0 = 0.716
    => clamped to [0.60, 1.65] = 0.716
    """
    amp = compute_player_amplifier(
        edge_fit=1.00,
        env_fit=0.70,
        jersey_score=0.09,
        repeat_set_pressure_score=0.0,
        rest_advantage_factor=1.0,
    )
    assert 0.70 <= amp <= 0.73, f"expected ~0.716, got {amp}"


def test_amplifier_clamps_to_max_when_factors_align() -> None:
    """Stacked positives — should clamp to AMPLIFIER_MAX=1.65."""
    amp = compute_player_amplifier(
        edge_fit=1.20,
        env_fit=1.15,
        jersey_score=1.0,
        repeat_set_pressure_score=1.0,
        rest_advantage_factor=1.10,
    )
    assert amp == AMPLIFIER_MAX


def test_amplifier_clamps_to_min_when_factors_stack_negative() -> None:
    amp = compute_player_amplifier(
        edge_fit=0.85,
        env_fit=0.70,
        jersey_score=0.0,
        repeat_set_pressure_score=0.0,
        rest_advantage_factor=0.95,
    )
    # 0.85 * 0.70 * 1.0 * 1.0 * 0.95 = 0.565 → clamped to 0.60
    assert amp == AMPLIFIER_MIN


# ---------------------------------------------------------------------------
# Repeat-set gate: only triggers when jersey_score is top-quartile


def test_repeat_set_factor_gated_by_low_jersey_score() -> None:
    """High repeat_set_pressure_score but LOW jersey_score → no 1.10× bump."""
    amp_no_gate = compute_player_amplifier(
        edge_fit=1.00,
        env_fit=1.00,
        jersey_score=0.2,  # below 0.75 gate
        repeat_set_pressure_score=1.0,
        rest_advantage_factor=1.0,
    )
    # = 1.00 * 1.00 * (1.0 + 0.25*0.2) * 1.0 * 1.0 = 1.05
    assert abs(amp_no_gate - 1.05) < 1e-6


def test_repeat_set_factor_applied_when_jersey_score_high() -> None:
    """High repeat_set_pressure_score AND high jersey_score → 1.10× bump."""
    amp = compute_player_amplifier(
        edge_fit=1.00,
        env_fit=1.00,
        jersey_score=0.9,  # above gate
        repeat_set_pressure_score=1.5,  # above 0.5
        rest_advantage_factor=1.0,
    )
    # = 1.00 * 1.00 * (1.0 + 0.25*0.9) * 1.10 * 1.0 = 1.225 * 1.10 = 1.3475
    assert abs(amp - 1.3475) < 1e-3


# ---------------------------------------------------------------------------
# Tier classification


def test_tier_surfaced_at_10pp() -> None:
    assert classify_pick_tier(10.0) == "surfaced"
    assert classify_pick_tier(15.7) == "surfaced"


def test_tier_combo_only_in_5_to_10_range() -> None:
    assert classify_pick_tier(5.0) == "combo_only"
    assert classify_pick_tier(9.9) == "combo_only"


def test_tier_skipped_below_5() -> None:
    assert classify_pick_tier(4.9) == "skipped"
    assert classify_pick_tier(-3.0) == "skipped"


# ---------------------------------------------------------------------------
# Jersey → edge mapping


def test_jersey_to_edge_left_jerseys() -> None:
    for j in (4, 5, 11):
        assert jersey_to_edge_label(j) == "left"


def test_jersey_to_edge_right_jerseys() -> None:
    for j in (2, 3, 12):
        assert jersey_to_edge_label(j) == "right"


def test_jersey_to_edge_middle_jerseys() -> None:
    for j in (1, 6, 7, 8, 9, 10, 13):
        assert jersey_to_edge_label(j) == "middle"


def test_jersey_to_edge_bench_is_unknown() -> None:
    assert jersey_to_edge_label(14) == "unknown"
    assert jersey_to_edge_label(17) == "unknown"


# ---------------------------------------------------------------------------
# DataFrame application


def test_apply_amplifier_to_dataframe_smoke() -> None:
    """End-to-end vectorised application produces expected columns."""
    df = pd.DataFrame(
        {
            "player_id": [1, 2, 3],
            "jersey_number": [2, 11, 7],
            "position_code": ["WG", "SR", "HB"],
            "blowout_risk_flag": ["HIGH", "HIGH", "LOW"],
            "jersey_matchup_score": [1.0, 0.1, 0.5],
            "repeat_set_pressure_score": [0.6, 0.0, 0.0],
            "rest_advantage_factor": [1.0, 1.0, 1.05],
            "opp_tries_conceded_pct_left_edge": [0.1, 0.4, 0.3],
            "opp_tries_conceded_pct_middle": [0.5, 0.2, 0.3],
            "opp_tries_conceded_pct_right_edge": [0.4, 0.4, 0.4],
            "edge": [0.15, 0.157, 0.12],
        }
    )
    out = apply_amplifier_to_dataframe(df)
    for col in ("amplifier", "effective_edge_pp", "pick_tier", "edge_fit_factor", "env_fit_factor"):
        assert col in out.columns
    assert (out["amplifier"] >= AMPLIFIER_MIN).all()
    assert (out["amplifier"] <= AMPLIFIER_MAX).all()
    # Row 0 is a WG in a HIGH blowout with top jersey score → should be surfaced
    assert out.iloc[0]["pick_tier"] == "surfaced"
    # Row 1 SR in blowout with low jersey → softened
    assert out.iloc[1]["amplifier"] < 1.0


def test_compute_effective_edge_pp_blend_at_default_tilt() -> None:
    """With AMPLIFIER_TILT=0.4, amp=0.7 gives multiplier=0.6+0.4*0.7=0.88.

    15.7 * 0.88 = 13.816. The amplifier acts as a 25-30% tilt, not a full
    multiplier — strong raw-edge picks survive a soft matchup.
    """
    assert compute_effective_edge_pp(15.7, 0.7) == pytest.approx(13.816)


def test_compute_effective_edge_pp_full_multiplier_when_tilt_one() -> None:
    """tilt=1.0 reproduces the original full-multiplier behaviour."""
    assert compute_effective_edge_pp(15.7, 0.7, tilt=1.0) == pytest.approx(10.99)


def test_compute_effective_edge_pp_no_change_when_tilt_zero() -> None:
    """tilt=0.0 means the amplifier has no effect."""
    assert compute_effective_edge_pp(15.7, 0.7, tilt=0.0) == pytest.approx(15.7)
    assert compute_effective_edge_pp(15.7, 1.5, tilt=0.0) == pytest.approx(15.7)
