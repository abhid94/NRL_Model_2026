"""Player matchup amplifier and effective-edge classification.

The amplifier is a 5-factor multiplier in ``[0.60, 1.65]`` applied to the
model's raw edge (in percentage points) to produce ``effective_edge_pp``.
Picks ranked by effective edge are surfaced (>= +10pp), demoted to
combos/slates only (+5 to +10pp), or skipped (< +5pp).

Factors:
1. Edge fit — does the player's edge classification match the opponent's
   worst-conceded edge? (1.20× / 1.00× / 0.85×)
2. Environment fit — blowout-HIGH games favour WG/FB but punish FE/SR/HB
   (the R10 lesson). (1.15× / 1.00× / 0.70×)
3. Jersey vulnerability — linear in jersey_matchup_score (1.0 to 1.25×).
4. Repeat-set pressure — 1.10× ONLY when the player's jersey_matchup_score
   is also top-quartile (the multiplicative gate per user decision).
5. Rest advantage — 0.95× / 1.00× / 1.05× / 1.10× (full bye advantage).

Final amplifier = clamp(product of factors, 0.60, 1.65).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

AMPLIFIER_MIN: float = 0.60
AMPLIFIER_MAX: float = 1.65

EDGE_FIT_STRONG: float = 1.20
EDGE_FIT_NEUTRAL: float = 1.00
EDGE_FIT_AGAINST: float = 0.85

ENV_FIT_BLOWOUT_WG: float = 1.15
ENV_FIT_CLOSE_NEUTRAL: float = 1.00
ENV_FIT_BLOWOUT_NONWG: float = 0.70

JERSEY_FACTOR_BASE: float = 1.00
JERSEY_FACTOR_MAX_BUMP: float = 0.25  # so jersey_score=1.0 → 1.25×

REPEAT_SET_FACTOR: float = 1.10
REPEAT_SET_JERSEY_GATE: float = 0.75  # only applied when jersey_score >= this

REST_FACTOR_NEUTRAL: float = 1.00
REST_FACTOR_BUMP: float = 1.05
REST_FACTOR_PENALTY: float = 0.95
REST_FACTOR_BYE_BONUS: float = 1.10

SURFACED_THRESHOLD_PP: float = 10.0
COMBO_THRESHOLD_PP: float = 5.0

# Tilt blend: how much of the amplifier signal actually shifts the edge.
# 0.0 = amplifier has no effect; 1.0 = full multiplier.
# 0.4 means ±25-30% shift max, so strong raw-edge picks (e.g., +20pp) survive
# even with a 0.7× softening (effective = 20 * (0.6 + 0.4*0.7) = +17.6pp).
# Retro on R6-R10 showed full-multiplier mode flipped wins to losses by
# substituting strong raw-edge picks with marginal amplifier-boosted ones;
# the tilt approach lets raw-edge anchor while amplifier resolves ties.
AMPLIFIER_TILT: float = 0.4

PickTier = Literal["surfaced", "combo_only", "skipped"]


@dataclass(frozen=True)
class AmplifierFactors:
    """Breakdown of the 5 amplifier factors for diagnostic display."""

    edge_fit: float
    env_fit: float
    jersey: float
    repeat_set: float
    rest: float

    @property
    def product(self) -> float:
        return self.edge_fit * self.env_fit * self.jersey * self.repeat_set * self.rest

    @property
    def clamped(self) -> float:
        return float(np.clip(self.product, AMPLIFIER_MIN, AMPLIFIER_MAX))


def compute_player_amplifier(
    *,
    edge_fit: float,
    env_fit: float,
    jersey_score: float,
    repeat_set_pressure_score: float,
    rest_advantage_factor: float,
    jersey_top_quartile_threshold: float = REPEAT_SET_JERSEY_GATE,
) -> float:
    """Combine the 5 factors into the clamped amplifier.

    ``repeat_set_pressure_score`` is the raw composite from the matchup pack;
    we apply the 1.10× bump only when the player's ``jersey_score`` is also
    high (top-quartile gate per user decision) — preventing universal team
    tilts that don't reward the player's specific matchup.
    """
    repeat_factor = REPEAT_SET_FACTOR if (
        repeat_set_pressure_score >= 0.5
        and jersey_score >= jersey_top_quartile_threshold
    ) else 1.0

    factors = AmplifierFactors(
        edge_fit=edge_fit,
        env_fit=env_fit,
        jersey=JERSEY_FACTOR_BASE + JERSEY_FACTOR_MAX_BUMP * float(jersey_score or 0.0),
        repeat_set=repeat_factor,
        rest=float(rest_advantage_factor or 1.0),
    )
    return factors.clamped


def compute_edge_fit(
    *,
    player_edge: str,
    opp_worst_edge: str,
) -> float:
    """Edge fit factor based on whether the player's edge matches opp weakness.

    ``player_edge`` ∈ {"left", "middle", "right", "unknown"}.
    ``opp_worst_edge`` ∈ {"left", "middle", "right"} — the edge with the
    HIGHEST opponent concede share.
    """
    if player_edge == "unknown" or player_edge is None:
        return EDGE_FIT_NEUTRAL
    if player_edge == opp_worst_edge:
        return EDGE_FIT_STRONG
    if player_edge == "middle" or opp_worst_edge == "middle":
        return EDGE_FIT_NEUTRAL
    # Opposite edges
    return EDGE_FIT_AGAINST


def compute_env_fit(
    *,
    position_code: str,
    blowout_risk_flag: str,
) -> float:
    """Environment fit: blowout favours WG/FB, hurts spine + back row."""
    if blowout_risk_flag in ("LOW", "MED"):
        return ENV_FIT_CLOSE_NEUTRAL
    # HIGH blowout
    if position_code in ("WG", "FB"):
        return ENV_FIT_BLOWOUT_WG
    if position_code in ("CE",):
        return ENV_FIT_CLOSE_NEUTRAL  # centres unaffected
    return ENV_FIT_BLOWOUT_NONWG


def classify_pick_tier(effective_edge_pp: float) -> PickTier:
    """Bucket the effective edge into surfaced / combo / skipped."""
    if effective_edge_pp >= SURFACED_THRESHOLD_PP:
        return "surfaced"
    if effective_edge_pp >= COMBO_THRESHOLD_PP:
        return "combo_only"
    return "skipped"


def jersey_to_edge_label(jersey_number: int | None) -> str:
    """Map jersey number → edge label using the project convention."""
    if jersey_number is None or pd.isna(jersey_number):
        return "unknown"
    j = int(jersey_number)
    if j in (4, 5, 11):
        return "left"
    if j in (2, 3, 12):
        return "right"
    if j in (1, 6, 7, 8, 9, 10, 13):
        return "middle"
    return "unknown"


def opponent_worst_edge(pack_row: pd.Series) -> str:
    """Identify the opponent's weakest defensive edge from the pack row."""
    cols = {
        "left": pack_row.get("opp_tries_conceded_pct_left_edge", 0.0) or 0.0,
        "middle": pack_row.get("opp_tries_conceded_pct_middle", 0.0) or 0.0,
        "right": pack_row.get("opp_tries_conceded_pct_right_edge", 0.0) or 0.0,
    }
    # Use middle as the default if all are tied
    return max(cols, key=lambda k: cols[k])


def compute_effective_edge_pp(
    model_edge_pp: float, amplifier: float, *, tilt: float = AMPLIFIER_TILT
) -> float:
    """Blend raw model edge with the matchup amplifier.

    ``effective = model_edge_pp * (1 - tilt + tilt * amplifier)``

    With ``tilt=0.4`` (default), a 1.65× amplifier becomes a 1.26× multiplier
    and a 0.60× amplifier becomes a 0.84× multiplier. This keeps strong raw
    edges anchored — the amplifier acts as a tilt, not a full multiplier.
    See AMPLIFIER_TILT docstring for the retro evidence behind this default.
    """
    blended = 1.0 - tilt + tilt * float(amplifier)
    return float(model_edge_pp) * blended


def apply_amplifier_to_dataframe(
    df: pd.DataFrame,
    *,
    model_edge_col: str = "edge",
) -> pd.DataFrame:
    """Vectorised application of the amplifier across a (predictions ⨝ pack) frame.

    Expects the input to already have ``jersey_number``, ``position_code``,
    ``blowout_risk_flag``, ``jersey_matchup_score``, ``repeat_set_pressure_score``,
    ``rest_advantage_factor``, ``opp_tries_conceded_pct_{left_edge,middle,right_edge}``
    and a model-edge column. Adds ``amplifier``, ``effective_edge_pp``,
    ``pick_tier``, ``edge_fit_factor``, ``env_fit_factor`` columns.
    """
    out = df.copy()

    edge_label = out["jersey_number"].apply(jersey_to_edge_label)
    worst_edge = out.apply(opponent_worst_edge, axis=1)

    def _series_or_default(col: str, default) -> pd.Series:
        if col in out.columns:
            return out[col]
        return pd.Series([default] * len(out), index=out.index)

    position_codes = _series_or_default("position_code", "")
    blowout_flags = _series_or_default("blowout_risk_flag", "LOW")
    jersey_scores = _series_or_default("jersey_matchup_score", 0.0)
    repeat_set_scores = _series_or_default("repeat_set_pressure_score", 0.0)
    rest_factors = _series_or_default("rest_advantage_factor", 1.0)

    out["edge_fit_factor"] = [
        compute_edge_fit(player_edge=p, opp_worst_edge=w)
        for p, w in zip(edge_label, worst_edge)
    ]
    out["env_fit_factor"] = [
        compute_env_fit(
            position_code=str(p) if pd.notna(p) else "",
            blowout_risk_flag=str(b) if pd.notna(b) else "LOW",
        )
        for p, b in zip(position_codes, blowout_flags)
    ]

    out["amplifier"] = [
        compute_player_amplifier(
            edge_fit=ef,
            env_fit=evf,
            jersey_score=js if pd.notna(js) else 0.0,
            repeat_set_pressure_score=rsps if pd.notna(rsps) else 0.0,
            rest_advantage_factor=raf if pd.notna(raf) else 1.0,
        )
        for ef, evf, js, rsps, raf in zip(
            out["edge_fit_factor"],
            out["env_fit_factor"],
            jersey_scores,
            repeat_set_scores,
            rest_factors,
        )
    ]

    # model_edge in the predictions CSV is fractional (0.157), convert to pp.
    edge_pp = out[model_edge_col].astype(float) * 100.0
    out["model_edge_pp"] = edge_pp
    # Tilt blend keeps strong raw-edge picks anchored — see AMPLIFIER_TILT.
    out["effective_edge_pp"] = [
        compute_effective_edge_pp(e, a) for e, a in zip(edge_pp, out["amplifier"])
    ]
    out["pick_tier"] = out["effective_edge_pp"].apply(classify_pick_tier)
    return out
