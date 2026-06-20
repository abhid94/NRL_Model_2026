"""Tests for the player_matcher name disambiguation logic."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.ingestion.player_matcher import match_player_name


def _known(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["normalised_display_name"] = df["display_name"].str.lower()
    df["surname_lower"] = df["surname"].str.lower().str.strip()
    return df


def test_tier3_rejects_wrong_first_initial_within_squad():
    """Reproduces the Preston-vs-Jordan-Riki bug.

    Preston Riki signed for the Broncos in 2026 but had only Dolphins history
    in 2024-25. Tier 3 used to fall back to surname-only and assign him Jordan
    Riki's player_id (the only "Riki" with Broncos history).

    The fix requires first-initial agreement at Tier 3 when the scraped name
    has both a first and last part.
    """
    BRONCOS = 322
    DOLPHINS = 329

    known = _known([
        {"player_id": 1019537, "display_name": "J.Riki",
         "firstname": "Jordan", "surname": "Riki", "squad_ids": [BRONCOS]},
        {"player_id": 1025378, "display_name": "P.Riki",
         "firstname": "Preston", "surname": "Riki", "squad_ids": [DOLPHINS]},
    ])

    pid, match_type, conf = match_player_name(
        "Preston Riki", BRONCOS, known, mapping_cache={}
    )

    assert pid == 1025378, (
        f"Expected Preston Riki (1025378), got {pid} via {match_type}"
    )


def test_tier3_still_matches_when_initial_agrees():
    """A scraped 'Jordan Riki' for the Broncos must still resolve to J.Riki
    via the squad-restricted path."""
    BRONCOS = 322
    DOLPHINS = 329

    known = _known([
        {"player_id": 1019537, "display_name": "J.Riki",
         "firstname": "Jordan", "surname": "Riki", "squad_ids": [BRONCOS]},
        {"player_id": 1025378, "display_name": "P.Riki",
         "firstname": "Preston", "surname": "Riki", "squad_ids": [DOLPHINS]},
    ])

    pid, _, _ = match_player_name(
        "Jordan Riki", BRONCOS, known, mapping_cache={}
    )
    assert pid == 1019537


def test_tier3_surname_only_scrape_still_works():
    """Single-name scrapes (no first name) should still match by surname alone
    — that's the legitimate use of Tier 3 surname-only matching."""
    SQUAD = 100
    known = _known([
        {"player_id": 1, "display_name": "John Smith",
         "firstname": "John", "surname": "Smith", "squad_ids": [SQUAD]},
    ])

    pid, match_type, _ = match_player_name(
        "Smith", SQUAD, known, mapping_cache={}
    )
    assert pid == 1
    assert match_type in {"surname", "fuzzy", "normalised"}


def test_disambiguates_two_same_surname_teammates_via_initial():
    """Two players sharing a surname AND a squad should disambiguate by initial
    (Tier 2.5), not collapse to one via Tier 3."""
    STORM = 200
    known = _known([
        {"player_id": 10, "display_name": "K.Bromwich",
         "firstname": "Kenny", "surname": "Bromwich", "squad_ids": [STORM]},
        {"player_id": 11, "display_name": "J.Bromwich",
         "firstname": "Jesse", "surname": "Bromwich", "squad_ids": [STORM]},
    ])

    kenny, _, _ = match_player_name("Kenny Bromwich", STORM, known, mapping_cache={})
    jesse, _, _ = match_player_name("Jesse Bromwich", STORM, known, mapping_cache={})
    assert kenny == 10
    assert jesse == 11
