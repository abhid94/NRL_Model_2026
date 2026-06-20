"""Tests for robust position-label normalization (the position-bug fix).

The HTML position errors came from a fragile exact-label map that silently
dropped source variants ("Five-Eighth", "Second Row", "Interchange") and fell
back to the jersey guess. These tests pin the normalizer that replaced it.
"""

from __future__ import annotations

import sqlite3

import pytest

from src.config import (
    ELIGIBLE_POSITION_CODES,
    normalize_position_label,
    position_code_from_label,
)


@pytest.mark.parametrize("label,code", [
    ("Fullback", "FB"),
    ("Wing", "WG"),
    ("Winger", "WG"),
    ("Left Wing", "WG"),
    ("Centre", "CE"),
    ("Center", "CE"),
    ("Five-Eighth", "FE"),   # nrl.com / player_stats variant (capital E)
    ("Five-eighth", "FE"),   # config canonical label
    ("Halfback", "HB"),
    ("Prop", "PR"),
    ("Hooker", "HK"),
    ("Second Row", "SR"),    # variant the old map dropped
    ("2nd Row", "SR"),
    ("Back Row", "SR"),
    ("Lock", "LK"),
    ("Interchange", "INT"),
    ("Bench", "INT"),
])
def test_known_labels_map_to_codes(label, code):
    assert position_code_from_label(label) == code


def test_unknown_label_returns_none():
    assert position_code_from_label("Mascot") is None
    assert position_code_from_label("") is None
    assert position_code_from_label(None) is None


def test_normalization_is_case_and_punctuation_insensitive():
    assert normalize_position_label("Five-Eighth") == "five eighth"
    assert normalize_position_label("  SECOND_ROW ") == "second row"
    assert position_code_from_label("five-eighth") == position_code_from_label("FIVE EIGHTH")


def test_backrower_on_edge_becomes_eligible():
    """A bench player (jersey 14) who actually played Second Row maps to SR,
    which IS an eligible betting position — the exact deployment correction the
    backfill restores (previously shown as 'Interchange', ineligible)."""
    code = position_code_from_label("Second Row")
    assert code == "SR"
    assert code in ELIGIBLE_POSITION_CODES


def test_all_player_stats_2026_labels_map():
    """Every realized position label in player_stats_2026 must map to a code,
    otherwise the backfill would silently fall back to the jersey guess."""
    conn = sqlite3.connect("data/nrl_data.db")
    try:
        labels = [r[0] for r in conn.execute(
            "SELECT DISTINCT position FROM player_stats_2026 "
            "WHERE position IS NOT NULL AND position != ''"
        ).fetchall()]
    finally:
        conn.close()
    unmapped = [lbl for lbl in labels if position_code_from_label(lbl) is None]
    assert unmapped == [], f"Unmapped position labels: {unmapped}"
