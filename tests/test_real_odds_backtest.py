"""Tests for the real-odds 2026 backtest harness.

Validate the load-bearing arithmetic: ROI resolution against real prices, the
edge threshold gate, naive/devigged implied probabilities, and the best-of-8
line-shopping invariant in get_round_bookmaker_odds.
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
import pytest

from scripts.run_real_odds_backtest_2026 import _implied, simulate
from src.config import ELIGIBLE_POSITION_CODES
from src.evaluation.backtest import BacktestConfig
from src.odds.bookmaker import get_round_bookmaker_odds
from src.odds.devig import devig_bookmaker_ats

POS = "WG"  # an eligible back position


def _round_df(rows: list[dict]) -> pd.DataFrame:
    """Build a synthetic per-round frame with the columns simulate() needs."""
    df = pd.DataFrame(rows)
    # consensus column is only used for the CLV proxy; default NaN is fine
    if "consensus_devig_prob" not in df.columns:
        df["consensus_devig_prob"] = np.nan
    return df


def test_eligible_position_constant():
    assert POS in ELIGIBLE_POSITION_CODES


def test_naive_edge_roi_hand_calc():
    """Two flat-staked bets in different matches: one wins at 3.0, one loses at 4.0.

    Staked = 200, payout = 1*300 + 0 = 300, profit = 100, ROI = +50%.
    """
    rd = _round_df([
        {"match_id": 1, "player_id": 10, "position_code": POS, "scored_try": 1,
         "model_prob": 0.50, "best_odds": 3.0, "best_bookmaker": "sportsbet"},
        {"match_id": 2, "player_id": 20, "position_code": POS, "scored_try": 0,
         "model_prob": 0.50, "best_odds": 4.0, "best_bookmaker": "tab"},
    ])
    config = BacktestConfig(flat_stake=100.0, min_edge=0.05)
    res = simulate({1: rd}, "naive", "best", config, corrections={}, min_edge=0.05)

    assert res["n_bets"] == 2
    assert res["staked"] == pytest.approx(200.0)
    assert res["profit"] == pytest.approx(100.0)
    assert res["roi"] == pytest.approx(0.5)
    assert res["hit_rate"] == pytest.approx(0.5)


def test_zero_bets_when_below_threshold():
    """All edges below min_edge → no bets, ROI 0."""
    rd = _round_df([
        {"match_id": 1, "player_id": 10, "position_code": POS, "scored_try": 1,
         "model_prob": 0.30, "best_odds": 3.0, "best_bookmaker": "sportsbet"},  # implied .333, edge<0
        {"match_id": 2, "player_id": 20, "position_code": POS, "scored_try": 0,
         "model_prob": 0.24, "best_odds": 4.0, "best_bookmaker": "tab"},  # implied .25, edge<0
    ])
    config = BacktestConfig(flat_stake=100.0, min_edge=0.05)
    res = simulate({1: rd}, "naive", "best", config, corrections={}, min_edge=0.05)
    assert res["n_bets"] == 0
    assert res["roi"] == 0.0


def test_ineligible_position_excluded():
    """A prop (PR, not in eligible backs/spine set) is never bet."""
    rd = _round_df([
        {"match_id": 1, "player_id": 10, "position_code": "PR", "scored_try": 1,
         "model_prob": 0.90, "best_odds": 3.0, "best_bookmaker": "sportsbet"},
    ])
    config = BacktestConfig(flat_stake=100.0, min_edge=0.05)
    res = simulate({1: rd}, "naive", "best", config, corrections={}, min_edge=0.05)
    assert res["n_bets"] == 0


def test_implied_naive_and_devig():
    """Naive implied = 1/odds; devigged implied multiplies by the book correction."""
    assert _implied(4.0, "sportsbet", "naive", {}) == pytest.approx(0.25)
    # devig with explicit correction 0.9 → 0.25 * 0.9 = 0.225
    val = _implied(4.0, "sportsbet", "devig", {"sportsbet": 0.9})
    assert val == pytest.approx(devig_bookmaker_ats(4.0, bookmaker_correction=0.9))
    assert val == pytest.approx(0.225)
    # devigged prob is always <= naive (margin removed)
    assert val < _implied(4.0, "sportsbet", "naive", {})


def test_line_shop_best_ge_single_book():
    """get_round_bookmaker_odds picks the highest decimal odds across books,
    and best_odds >= every single-book price for that player."""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE matches_9999 (match_id INT, round_number INT)")
    conn.execute("INSERT INTO matches_9999 VALUES (1, 1)")
    conn.execute(
        "CREATE TABLE bookmaker_odds_9999 "
        "(match_id INT, player_id INT, bookmaker TEXT, decimal_odds REAL, "
        " implied_probability REAL, snapshot_type TEXT)"
    )
    rows = [
        (1, 100, "sportsbet", 3.0, 1 / 3.0, "closing"),
        (1, 100, "tab", 3.5, 1 / 3.5, "closing"),       # best
        (1, 100, "ladbrokes_au", 2.8, 1 / 2.8, "closing"),
    ]
    conn.executemany(
        "INSERT INTO bookmaker_odds_9999 VALUES (?,?,?,?,?,?)", rows
    )
    conn.commit()

    result = get_round_bookmaker_odds(conn, 1, 9999)
    conn.close()

    assert len(result) == 1
    row = result.iloc[0]
    assert row["best_odds"] == pytest.approx(3.5)
    assert row["best_bookmaker"] == "tab"
    for col in ["odds_sportsbet", "odds_tab", "odds_ladbrokes_au"]:
        assert row["best_odds"] >= row[col]
