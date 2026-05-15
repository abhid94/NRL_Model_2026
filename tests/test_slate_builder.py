"""Tests for the 4-slate composition + partial-hit analytics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reporting.slate_builder import (
    SLATE_NAMES,
    Slate,
    SlateLeg,
    build_round_slates,
    compute_partial_hit_probs,
    compute_slate_hit_distribution,
    poisson_binomial_pmf,
)


def _make_predictions_df(num_matches: int = 8, players_per_match: int = 20) -> pd.DataFrame:
    """Synthesize a predictions frame across 8 games × 20 candidates."""
    rng = np.random.default_rng(42)
    rows = []
    for mid in range(101, 101 + num_matches):
        for pid in range(players_per_match):
            position = rng.choice(["WG", "CE", "FB", "FE", "HB", "SR", "LK"], p=[0.2, 0.2, 0.08, 0.13, 0.13, 0.2, 0.06])
            jersey = {"WG": rng.choice([2, 5]), "CE": rng.choice([3, 4]), "FB": 1,
                      "FE": 6, "HB": 7, "SR": rng.choice([11, 12]), "LK": 13}[position]
            odds = float(rng.uniform(1.7, 8.0))
            model_prob = max(0.05, min(0.65, 1.0 / odds + rng.normal(0, 0.06)))
            implied = 1.0 / odds
            edge_pp = (model_prob - implied) * 100.0
            amplifier = float(rng.uniform(0.7, 1.5))
            rows.append(
                {
                    "match_id": mid,
                    "player_id": pid + mid * 1000,
                    "player_name": f"Player{pid}",
                    "squad_name": f"Squad{mid}",
                    "position_code": position,
                    "jersey_number": jersey,
                    "best_odds": round(odds, 2),
                    "best_bookmaker": "test_bk",
                    "model_prob": model_prob,
                    "edge": model_prob - implied,
                    "model_edge_pp": edge_pp,
                    "amplifier": amplifier,
                    "effective_edge_pp": edge_pp * amplifier,
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# build_round_slates


def test_build_round_slates_returns_4_named_slates() -> None:
    df = _make_predictions_df()
    slates = build_round_slates(df)
    assert set(slates.keys()) == set(SLATE_NAMES)


def test_each_slate_has_at_most_one_leg_per_match() -> None:
    df = _make_predictions_df()
    slates = build_round_slates(df)
    for name, slate in slates.items():
        match_ids = [leg.match_id for leg in slate.legs]
        assert len(match_ids) == len(set(match_ids)), (
            f"slate {name} has duplicate match_ids: {match_ids}"
        )


def test_chalk_slate_legs_are_back_positions() -> None:
    df = _make_predictions_df()
    slates = build_round_slates(df)
    for leg in slates["CHALK"].legs:
        assert leg.position_code in ("WG", "FB", "CE"), (
            f"CHALK leg has non-back position {leg.position_code}"
        )


def test_value_slate_odds_are_in_band() -> None:
    df = _make_predictions_df()
    slates = build_round_slates(df)
    for leg in slates["VALUE"].legs:
        assert 2.40 <= leg.odds <= 5.00, f"VALUE leg odds {leg.odds} outside [2.40, 5.00]"


def test_spine_variance_slate_minimum_odds() -> None:
    df = _make_predictions_df()
    slates = build_round_slates(df)
    for leg in slates["SPINE_VARIANCE"].legs:
        assert leg.odds >= 3.00, f"SPINE leg odds {leg.odds} below 3.00"
        assert leg.position_code in ("FE", "HB", "SR", "LK")


def test_matchup_max_leg_is_max_effective_edge_per_match() -> None:
    df = _make_predictions_df()
    slates = build_round_slates(df)
    for leg in slates["MATCHUP_MAX"].legs:
        match_rows = df[df["match_id"] == leg.match_id]
        max_eff = match_rows["effective_edge_pp"].max()
        assert leg.effective_edge_pp == pytest.approx(max_eff)


def test_combined_odds_is_product_of_legs() -> None:
    legs = [
        SlateLeg(101, 1, "A", "X", "WG", 5, 2.0, "bk", 0.5, 5.0, 1.0, 5.0),
        SlateLeg(102, 2, "B", "Y", "WG", 2, 3.0, "bk", 0.33, 3.0, 1.0, 3.0),
        SlateLeg(103, 3, "C", "Z", "WG", 5, 1.5, "bk", 0.67, 7.0, 1.0, 7.0),
    ]
    slate = Slate(name="TEST", legs=legs)
    assert slate.combined_odds == pytest.approx(2.0 * 3.0 * 1.5)


# ---------------------------------------------------------------------------
# Partial-hit analytics


def test_poisson_binomial_pmf_sums_to_one() -> None:
    pmf = poisson_binomial_pmf([0.3, 0.5, 0.7, 0.2])
    assert abs(pmf.sum() - 1.0) < 1e-12


def test_poisson_binomial_matches_known_case() -> None:
    """For two coin flips at p=0.5 and p=0.5, P(0)=0.25, P(1)=0.5, P(2)=0.25."""
    pmf = poisson_binomial_pmf([0.5, 0.5])
    assert pmf[0] == pytest.approx(0.25)
    assert pmf[1] == pytest.approx(0.50)
    assert pmf[2] == pytest.approx(0.25)


def test_partial_hit_probs_returns_ge_n_keys() -> None:
    legs = [
        SlateLeg(i, i, "X", "Y", "WG", 5, 2.0, "bk", 0.45, 5.0, 1.0, 5.0)
        for i in range(8)
    ]
    slate = Slate(name="TEST", legs=legs)
    hits = compute_partial_hit_probs(slate)
    for k in ("ge_4", "ge_5", "ge_6", "ge_7", "ge_8"):
        assert k in hits
        assert 0.0 <= hits[k] <= 1.0
    # Monotone: more hits is less probable.
    assert hits["ge_4"] >= hits["ge_5"] >= hits["ge_6"] >= hits["ge_7"] >= hits["ge_8"]


def test_empty_slate_partial_hits_is_zero() -> None:
    hits = compute_partial_hit_probs(Slate(name="EMPTY"))
    for v in hits.values():
        assert v == 0.0
