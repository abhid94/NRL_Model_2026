"""Matchup feature pack builder.

One row per (match_id, player_id) for every starting player in NRL 2026
R1..as_of_round-1 matches. All rolling features are leakage-safe — every
``.rolling()`` is preceded by ``.shift(1)`` within the same statement so
features for round R use ONLY data from rounds < R.

Strictly 2026-only. No 2024/2025 fallback. No player-vs-player history
(sample too thin); aggregates at team and player level only.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Mapping

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Edge classification — matches src/config.py and src/features/edge_features.py.
LEFT_EDGE_JERSEYS: frozenset[int] = frozenset({4, 5, 11})
RIGHT_EDGE_JERSEYS: frozenset[int] = frozenset({2, 3, 12})
MIDDLE_JERSEYS: frozenset[int] = frozenset({1, 6, 7, 8, 9, 10, 13})

JERSEY_GROUPS: Mapping[str, frozenset[int]] = {
    "left": LEFT_EDGE_JERSEYS,
    "right": RIGHT_EDGE_JERSEYS,
    "middle": MIDDLE_JERSEYS,
}

# Jerseys broken out individually for opp_tries_conceded_by_jersey_J.
JERSEY_SLOTS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 11, 12, 13)

# Bayesian shrinkage shape — matches src/features/player_features.py:274-276.
BAYESIAN_K_JERSEY: float = 3.0  # shrink small samples to comp mean
DEFAULT_ROLLING_WINDOW: int = 5


def build_matchup_pack(
    conn: sqlite3.Connection,
    as_of_round: int,
    *,
    window: int = DEFAULT_ROLLING_WINDOW,
) -> pd.DataFrame:
    """Build the matchup feature pack through round ``as_of_round - 1``.

    Parameters
    ----------
    conn : sqlite3.Connection
        Open SQLite connection to ``data/nrl_data.db``.
    as_of_round : int
        Round we are projecting FOR. Features use data ONLY from rounds
        ``1..as_of_round - 1``. Must be >= 2.
    window : int, default 5
        Rolling window size for team/player aggregates.

    Returns
    -------
    pd.DataFrame
        One row per (match_id, player_id) for every starting player in
        every match where ``round_number <= as_of_round``. First-round
        rows will be NaN (no prior history). Columns documented in
        ``docs/plans/matchup_brief_template.md``.
    """
    if as_of_round < 2:
        raise ValueError(
            f"as_of_round must be >= 2 (need at least 1 prior round); got {as_of_round}"
        )

    raise NotImplementedError(
        "build_matchup_pack body is built incrementally across Tasks 2-7. "
        "Task 1 ships the scaffold; subsequent tasks implement the tiers."
    )
