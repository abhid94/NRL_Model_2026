"""Matchup feature pack builder.

One row per (match_id, player_id) for every starting player in NRL 2026
R1..as_of_round-1 matches. All rolling features are leakage-safe — every
``.rolling()`` is preceded by ``.shift(1)`` within the same statement so
features for round R use ONLY data from rounds < R.

Strictly 2026-only. No 2024/2025 fallback. No player-vs-player history
(sample too thin); aggregates at team and player level only.

Tiers (see /Users/abhidutta/.claude/plans/round-10-is-about-compressed-tome.md):
* Tier 1 — team attack + opponent defence (edge %, jersey concede, repeat
  sets, GLDOs, field position, run metres, tackle breaks).
* Tier 2 — game-state context (rest days, ladder position, recent margin).
* Tier 3 — player situational (tries/100m, involvement %, blowout-vs-close
  rates, venue affinity).
* Tier 4 — market signals: DEFERRED to brief-time Trend Researcher fetch
  because betfair_markets_2026 does not exist and bookmaker_odds_2026
  only stores anytime_tryscorer. The pack leaves NaN columns as placeholders.
* Tier 5 — composite cross-products (expected match tries, blowout flag,
  edge_matchup_score_v2, jersey_matchup_score, pace mismatch, rest
  advantage, repeat-set pressure).
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Mapping

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants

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

# Position full name → code map (player_stats_2026.position uses full names).
POSITION_NAME_TO_CODE: Mapping[str, str] = {
    "Fullback": "FB",
    "Wing": "WG",
    "Centre": "CE",
    "Five-Eighth": "FE",
    "Halfback": "HB",
    "Lock": "LK",
    "Hooker": "HK",
    "Prop": "PR",
    "Second Row": "SR",
    "Interchange": "INT",
}

POSITION_GROUP: Mapping[str, str] = {
    "FB": "Back",
    "WG": "Back",
    "CE": "Back",
    "FE": "Halfback",
    "HB": "Halfback",
    "HK": "Hooker",
    "LK": "Forward",
    "SR": "Forward",
    "PR": "Forward",
    "INT": "Interchange",
}

# Bayesian shrinkage shape — matches src/features/player_features.py:274-276.
BAYESIAN_K_JERSEY: float = 3.0
DEFAULT_ROLLING_WINDOW: int = 5
SEASON: int = 2026


# ---------------------------------------------------------------------------
# Public entry point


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
        ``1..as_of_round - 1`` per the leakage rules. Must be >= 2.
    window : int, default 5
        Rolling window size for team/player aggregates.

    Returns
    -------
    pd.DataFrame
        One row per (match_id, player_id) for every starting player
        (jersey 1-17) in every match where ``round_number <= as_of_round``.
        Round-1 rows are NaN (no prior history). The frame is indexed by
        the default RangeIndex; ``match_id`` and ``player_id`` are columns.
    """
    if as_of_round < 2:
        raise ValueError(
            f"as_of_round must be >= 2 (need at least 1 prior round); got {as_of_round}"
        )

    matches = _load_matches(conn, as_of_round)
    player_stats = _load_player_stats(conn, as_of_round)
    team_stats = _load_team_stats(conn, as_of_round)
    team_lists = _load_team_lists(conn, as_of_round)
    score_flow = _load_score_flow(conn, as_of_round)

    if matches.empty:
        logger.warning("build_matchup_pack(as_of_round=%d) — no matches", as_of_round)
        return pd.DataFrame()

    team_attack = _compute_team_attack_features(team_stats, score_flow, window=window)
    team_defence = _compute_team_defence_features(
        team_stats, score_flow, window=window
    )
    team_context = _compute_team_context_features(matches, team_stats)
    player_features = _compute_player_features(
        player_stats, matches, window=window
    )
    edge_jersey = _compute_edge_and_jersey_features(
        score_flow, team_lists, team_stats, window=window
    )

    starters = _select_starting_players(team_lists, player_stats)

    pack = _assemble_pack(
        starters=starters,
        matches=matches,
        team_attack=team_attack,
        team_defence=team_defence,
        team_context=team_context,
        player_features=player_features,
        edge_jersey=edge_jersey,
    )

    pack = _compute_composite_features(pack)
    pack = _attach_market_signal_placeholders(pack)

    logger.info(
        "build_matchup_pack(as_of_round=%d) → %d rows × %d cols",
        as_of_round,
        len(pack),
        pack.shape[1],
    )
    return pack


# ---------------------------------------------------------------------------
# Loaders (read-only)


def _load_matches(conn: sqlite3.Connection, as_of_round: int) -> pd.DataFrame:
    matches = pd.read_sql_query(
        """
        SELECT match_id, round_number, home_squad_id, away_squad_id,
               venue_name, local_start_time, match_status
        FROM matches_2026
        WHERE round_number <= ?
        ORDER BY round_number, match_id
        """,
        conn,
        params=(as_of_round,),
    )
    matches["local_start_time_parsed"] = pd.to_datetime(
        matches["local_start_time"], errors="coerce", utc=True
    )
    return matches


def _load_player_stats(conn: sqlite3.Connection, as_of_round: int) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT ps.match_id, ps.player_id, ps.squad_id, ps.opponent_squad_id,
               ps.position, ps.jumper_number, ps.side,
               ps.tries, ps.try_assists, ps.line_breaks, ps.tackle_breaks,
               ps.run_metres, ps.kicks_general_play, ps.runs_dummy_half,
               m.round_number, m.home_squad_id, m.local_start_time
        FROM player_stats_2026 ps
        JOIN matches_2026 m ON ps.match_id = m.match_id
        WHERE m.round_number < ?
        ORDER BY ps.player_id, m.round_number, ps.match_id
        """,
        conn,
        params=(as_of_round,),
    )


def _load_team_stats(conn: sqlite3.Connection, as_of_round: int) -> pd.DataFrame:
    """Load played-match team stats plus synthetic NaN rows for the upcoming round.

    Including the upcoming round as NaN-rows lets ``.shift(1).rolling()`` project
    rolling features INTO the upcoming round using only prior actual matches
    (because shift(1) excludes the current/upcoming row from the window, and the
    NaN stats in the upcoming row don't pollute the rolling mean of prior values).
    """
    actual = pd.read_sql_query(
        """
        SELECT ts.match_id, ts.squad_id, ts.score, ts.tries,
               ts.completion_rate_percentage, ts.possession_percentage,
               ts.run_metres, ts.line_breaks, ts.tackle_breaks,
               ts.missed_tackles, ts.errors, ts.penalties_conceded,
               ts.handling_errors,
               ts.set_restarts, ts.set_restarts_ruck, ts.set_restarts_10m,
               ts.goal_line_dropouts,
               ts.time_in_opp_half, ts.time_in_opp20, ts.time_in_own20,
               ts.time_in_own_half,
               m.round_number, m.home_squad_id, m.away_squad_id,
               m.local_start_time
        FROM team_stats_2026 ts
        JOIN matches_2026 m ON ts.match_id = m.match_id
        WHERE m.round_number < ?
        ORDER BY ts.squad_id, m.round_number, ts.match_id
        """,
        conn,
        params=(as_of_round,),
    )

    # Synthetic upcoming-round rows: one per (match_id, home/away squad).
    upcoming_matches = pd.read_sql_query(
        """
        SELECT match_id, round_number, home_squad_id, away_squad_id,
               local_start_time
        FROM matches_2026
        WHERE round_number = ?
        """,
        conn,
        params=(as_of_round,),
    )
    if upcoming_matches.empty:
        return actual

    home_rows = upcoming_matches.copy()
    home_rows["squad_id"] = home_rows["home_squad_id"]
    away_rows = upcoming_matches.copy()
    away_rows["squad_id"] = away_rows["away_squad_id"]
    synthetic = pd.concat([home_rows, away_rows], ignore_index=True)

    # Set stat columns to NaN — shift(1).rolling() ignores them when computing
    # the upcoming-round projected value.
    stat_cols = [c for c in actual.columns if c not in (
        "match_id", "squad_id", "round_number", "home_squad_id", "away_squad_id",
        "local_start_time",
    )]
    for c in stat_cols:
        synthetic[c] = np.nan
    synthetic = synthetic[actual.columns]

    return pd.concat([actual, synthetic], ignore_index=True, sort=False)


def _load_team_lists(conn: sqlite3.Connection, as_of_round: int) -> pd.DataFrame:
    return pd.read_sql_query(
        """
        SELECT match_id, round_number, squad_id, player_id, jersey_number,
               position, scraped_position
        FROM team_lists_2026
        WHERE round_number <= ?
        ORDER BY round_number, match_id, squad_id, jersey_number
        """,
        conn,
        params=(as_of_round,),
    )


def _load_score_flow(conn: sqlite3.Connection, as_of_round: int) -> pd.DataFrame:
    sf = pd.read_sql_query(
        """
        SELECT sf.match_id, sf.squad_id, sf.player_id, sf.score_name,
               m.round_number, m.home_squad_id, m.away_squad_id
        FROM score_flow_2026 sf
        JOIN matches_2026 m ON sf.match_id = m.match_id
        WHERE m.round_number < ?
          AND sf.score_name IN ('try', 'penalty try')
        """,
        conn,
        params=(as_of_round,),
    )
    return sf


# ---------------------------------------------------------------------------
# Tier 1: team attack features


def _shift_rolling_mean(
    series: pd.Series, window: int = DEFAULT_ROLLING_WINDOW, min_periods: int = 1
) -> pd.Series:
    """Canonical leakage-safe rolling mean: shift first, then roll."""
    return series.shift(1).rolling(window=window, min_periods=min_periods).mean()


def _shift_rolling_sum(
    series: pd.Series, window: int = DEFAULT_ROLLING_WINDOW, min_periods: int = 1
) -> pd.Series:
    return series.shift(1).rolling(window=window, min_periods=min_periods).sum()


def _annotate_jersey_for_score_flow(
    score_flow: pd.DataFrame, team_lists: pd.DataFrame
) -> pd.DataFrame:
    """Attach jersey_number + edge-group to each scoring event."""
    keys = ["match_id", "squad_id", "player_id"]
    jerseys = team_lists[
        ["match_id", "squad_id", "player_id", "jersey_number"]
    ].drop_duplicates(subset=keys)
    merged = score_flow.merge(jerseys, on=keys, how="left")
    merged["jersey_number"] = merged["jersey_number"].astype("Int64")

    def classify(j: int | None) -> str:
        if j is None or pd.isna(j):
            return "unknown"
        j_int = int(j)
        if j_int in LEFT_EDGE_JERSEYS:
            return "left"
        if j_int in RIGHT_EDGE_JERSEYS:
            return "right"
        if j_int in MIDDLE_JERSEYS:
            return "middle"
        return "unknown"

    merged["edge"] = merged["jersey_number"].apply(classify)
    return merged


def _per_match_tries_by_edge(
    score_flow: pd.DataFrame, team_lists: pd.DataFrame
) -> pd.DataFrame:
    """Per (match_id, squad_id) tries broken down by left/middle/right edge."""
    annotated = _annotate_jersey_for_score_flow(score_flow, team_lists)
    pivot = (
        annotated.groupby(["match_id", "squad_id", "edge"]).size().unstack("edge", fill_value=0)
    )
    for col in ("left", "middle", "right", "unknown"):
        if col not in pivot.columns:
            pivot[col] = 0
    pivot = pivot.reset_index().rename(
        columns={
            "left": "tries_left",
            "middle": "tries_middle",
            "right": "tries_right",
            "unknown": "tries_edge_unknown",
        }
    )
    return pivot


def _per_match_tries_conceded_by_edge(
    score_flow_annotated: pd.DataFrame,
) -> pd.DataFrame:
    """Per (match_id, conceding_squad_id) tries given up, broken down by edge.

    The 'edge' classification is the attacker's edge (their jersey slot).
    """
    sf = score_flow_annotated.copy()
    sf["conceding_squad_id"] = np.where(
        sf["squad_id"] == sf["home_squad_id"],
        sf["away_squad_id"],
        sf["home_squad_id"],
    )
    pivot = (
        sf.groupby(["match_id", "conceding_squad_id", "edge"]).size().unstack("edge", fill_value=0)
    )
    for col in ("left", "middle", "right", "unknown"):
        if col not in pivot.columns:
            pivot[col] = 0
    pivot = pivot.reset_index().rename(
        columns={
            "left": "tries_conceded_left",
            "middle": "tries_conceded_middle",
            "right": "tries_conceded_right",
            "unknown": "tries_conceded_unknown",
            "conceding_squad_id": "squad_id",
        }
    )
    return pivot


def _per_match_tries_conceded_by_jersey(
    score_flow_annotated: pd.DataFrame,
) -> pd.DataFrame:
    """Per (match_id, conceding_squad_id, jersey_number) tries given up."""
    sf = score_flow_annotated.copy()
    sf["conceding_squad_id"] = np.where(
        sf["squad_id"] == sf["home_squad_id"],
        sf["away_squad_id"],
        sf["home_squad_id"],
    )
    sf = sf.dropna(subset=["jersey_number"]).copy()
    sf["jersey_number"] = sf["jersey_number"].astype(int)
    pivot = (
        sf.groupby(["match_id", "conceding_squad_id", "jersey_number"]).size().unstack("jersey_number", fill_value=0)
    )
    for j in JERSEY_SLOTS:
        if j not in pivot.columns:
            pivot[j] = 0
    pivot = pivot.reset_index().rename(columns={"conceding_squad_id": "squad_id"})
    pivot = pivot.rename(columns={j: f"tries_conceded_jersey_{j}" for j in JERSEY_SLOTS})
    keep_cols = ["match_id", "squad_id"] + [f"tries_conceded_jersey_{j}" for j in JERSEY_SLOTS]
    return pivot[keep_cols]


def _compute_edge_and_jersey_features(
    score_flow: pd.DataFrame,
    team_lists: pd.DataFrame,
    team_stats: pd.DataFrame,
    *,
    window: int = DEFAULT_ROLLING_WINDOW,
) -> pd.DataFrame:
    """Rolling per-edge attack-share and per-jersey/per-edge concede rates.

    Returns one row per (match_id, squad_id) — both played matches and synthetic
    upcoming-round rows (inherited from team_stats) — with these columns:

    * Attack-side (player's team perspective):
        ``team_tries_pct_left_edge``, ``..._middle``, ``..._right_edge``,
        ``team_tries_concentration_index``
    * Defence-side (player's team perspective — what they give up):
        ``opp_tries_conceded_pct_left_edge``, ``..._middle``, ``..._right_edge``,
        ``opp_tries_conceded_by_jersey_{1,2,3,4,5,6,7,11,12,13}`` with
        Bayesian shrinkage to comp mean when sample < ``BAYESIAN_K_JERSEY``.
    """
    if team_stats.empty:
        return pd.DataFrame()

    sf_annotated = _annotate_jersey_for_score_flow(score_flow, team_lists)
    edge_attack = _per_match_tries_by_edge(score_flow, team_lists)
    edge_concede = _per_match_tries_conceded_by_edge(sf_annotated)
    jersey_concede = _per_match_tries_conceded_by_jersey(sf_annotated)

    # Base frame: one row per (match_id, squad_id), real + synthetic.
    base = team_stats[
        ["match_id", "squad_id", "round_number"]
    ].drop_duplicates(subset=["match_id", "squad_id"]).copy()
    base = base.merge(edge_attack, on=["match_id", "squad_id"], how="left")
    base = base.merge(edge_concede, on=["match_id", "squad_id"], how="left")
    base = base.merge(jersey_concede, on=["match_id", "squad_id"], how="left")

    edge_attack_cols = ["tries_left", "tries_middle", "tries_right", "tries_edge_unknown"]
    edge_concede_cols = [
        "tries_conceded_left",
        "tries_conceded_middle",
        "tries_conceded_right",
        "tries_conceded_unknown",
    ]
    jersey_concede_cols = [f"tries_conceded_jersey_{j}" for j in JERSEY_SLOTS]
    for c in edge_attack_cols + edge_concede_cols + jersey_concede_cols:
        if c in base.columns:
            base[c] = base[c].fillna(0)

    base = base.sort_values(["squad_id", "round_number", "match_id"])
    grouped = base.groupby("squad_id", group_keys=False)

    # Rolling sums for edge / jersey concedes.
    for col in edge_attack_cols + edge_concede_cols + jersey_concede_cols:
        base[f"_roll_{col}"] = grouped[col].transform(
            lambda s: _shift_rolling_sum(s, window)
        )

    # Edge attack share: pct of last-5 tries by edge.
    total_attack = (
        base["_roll_tries_left"]
        + base["_roll_tries_middle"]
        + base["_roll_tries_right"]
        + base["_roll_tries_edge_unknown"]
    )
    total_attack_safe = total_attack.replace(0, np.nan)
    base["team_tries_pct_left_edge"] = base["_roll_tries_left"] / total_attack_safe
    base["team_tries_pct_middle"] = base["_roll_tries_middle"] / total_attack_safe
    base["team_tries_pct_right_edge"] = base["_roll_tries_right"] / total_attack_safe

    # Edge-attack concentration (Herfindahl).
    shares = base[
        ["team_tries_pct_left_edge", "team_tries_pct_middle", "team_tries_pct_right_edge"]
    ].fillna(0)
    base["team_tries_concentration_index"] = (shares**2).sum(axis=1)

    # Concede share.
    total_concede = (
        base["_roll_tries_conceded_left"]
        + base["_roll_tries_conceded_middle"]
        + base["_roll_tries_conceded_right"]
        + base["_roll_tries_conceded_unknown"]
    )
    total_concede_safe = total_concede.replace(0, np.nan)
    base["opp_tries_conceded_pct_left_edge"] = (
        base["_roll_tries_conceded_left"] / total_concede_safe
    )
    base["opp_tries_conceded_pct_middle"] = (
        base["_roll_tries_conceded_middle"] / total_concede_safe
    )
    base["opp_tries_conceded_pct_right_edge"] = (
        base["_roll_tries_conceded_right"] / total_concede_safe
    )

    # Per-jersey concedes with Bayesian shrinkage to comp mean.
    # Comp mean per jersey = average rolling concede across all teams.
    league_mean_jersey: dict[int, float] = {}
    for j in JERSEY_SLOTS:
        col = f"_roll_tries_conceded_jersey_{j}"
        league_mean_jersey[j] = float(base[col].mean()) if col in base.columns else 0.0

    # Track how many prior matches we have for shrinkage denominator.
    base["_n_prior_matches"] = (
        grouped.cumcount()
    )  # cumcount is 0 for first row; using as proxy for prior count

    for j in JERSEY_SLOTS:
        roll_col = f"_roll_tries_conceded_jersey_{j}"
        n = base["_n_prior_matches"].clip(upper=window).astype(float)
        prior = league_mean_jersey[j]
        # Bayesian blend: (n * observed + k * prior) / (n + k).
        base[f"opp_tries_conceded_by_jersey_{j}"] = (
            n * base[roll_col] + BAYESIAN_K_JERSEY * prior
        ) / (n + BAYESIAN_K_JERSEY)

    drop_cols = [c for c in base.columns if c.startswith("_roll_") or c == "_n_prior_matches"]
    drop_cols += edge_attack_cols + edge_concede_cols + jersey_concede_cols
    drop_cols = [c for c in drop_cols if c in base.columns]
    base = base.drop(columns=drop_cols)
    return base


def _compute_team_attack_features(
    team_stats: pd.DataFrame,
    score_flow: pd.DataFrame,
    *,
    window: int = DEFAULT_ROLLING_WINDOW,
) -> pd.DataFrame:
    """Tier 1 attack: rolling-window team-level offensive aggregates."""
    if team_stats.empty:
        return pd.DataFrame()

    df = team_stats.sort_values(["squad_id", "round_number", "match_id"]).copy()

    df["set_restarts_total"] = (
        df["set_restarts"].fillna(0)
        + df["set_restarts_ruck"].fillna(0)
        + df["set_restarts_10m"].fillna(0)
    )
    df["is_home"] = (df["squad_id"] == df["home_squad_id"]).astype(int)

    # Per-edge tries from score_flow
    score_flow_with_team_lists = score_flow.copy()
    edge_tries = (
        score_flow_with_team_lists.groupby(["match_id", "squad_id"]).size().rename("tries_from_sf")
    )
    df = df.merge(edge_tries.reset_index(), on=["match_id", "squad_id"], how="left")
    df["tries_from_sf"] = df["tries_from_sf"].fillna(0)

    grouped = df.groupby("squad_id", group_keys=False)

    df["team_tries_per_game"] = grouped["tries"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["team_avg_score_pg"] = grouped["score"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["team_avg_completion_pct"] = grouped["completion_rate_percentage"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["team_run_metres_per_game"] = grouped["run_metres"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["team_tackle_breaks_per_game"] = grouped["tackle_breaks"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["team_line_breaks_per_game"] = grouped["line_breaks"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["team_possession_pct"] = grouped["possession_percentage"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )

    df["team_set_restarts_per_game"] = grouped["set_restarts_total"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["team_gldo_forced_per_game"] = grouped["goal_line_dropouts"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["team_time_in_opp20_per_game"] = grouped["time_in_opp20"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )

    home_tries = df["tries"].where(df["is_home"] == 1)
    away_tries = df["tries"].where(df["is_home"] == 0)
    df["team_tries_per_game_home"] = (
        df.assign(_h=home_tries).groupby("squad_id")["_h"].transform(
            lambda s: _shift_rolling_mean(s, window * 2)
        )
    )
    df["team_tries_per_game_away"] = (
        df.assign(_a=away_tries).groupby("squad_id")["_a"].transform(
            lambda s: _shift_rolling_mean(s, window * 2)
        )
    )

    return df


def _compute_team_defence_features(
    team_stats: pd.DataFrame,
    score_flow: pd.DataFrame,
    *,
    window: int = DEFAULT_ROLLING_WINDOW,
) -> pd.DataFrame:
    """Tier 1 defence: rolling-window opponent-side aggregates.

    Returns one row per (match_id, squad_id) where squad_id is the DEFENDING
    team. Columns prefixed ``opp_*`` indicate "what THIS team gives up".
    """
    if team_stats.empty:
        return pd.DataFrame()

    df = team_stats.sort_values(["squad_id", "round_number", "match_id"]).copy()

    # Self-join to attach opponent's per-match stats: missed tackles & tries
    # the opposition scored against us.
    opp = df[
        [
            "match_id",
            "squad_id",
            "tries",
            "run_metres",
            "tackle_breaks",
            "line_breaks",
            "set_restarts",
            "set_restarts_ruck",
            "set_restarts_10m",
            "goal_line_dropouts",
            "time_in_opp20",
        ]
    ].rename(
        columns={
            "squad_id": "opp_squad_id",
            "tries": "tries_against",
            "run_metres": "run_metres_against",
            "tackle_breaks": "tackle_breaks_against",
            "line_breaks": "line_breaks_against",
            "set_restarts": "set_restarts_against",
            "set_restarts_ruck": "set_restarts_ruck_against",
            "set_restarts_10m": "set_restarts_10m_against",
            "goal_line_dropouts": "gldos_against",
            "time_in_opp20": "time_in_their_opp20_against",
        }
    )
    df = df.merge(opp, on="match_id", suffixes=("", "_dup"))
    df = df[df["opp_squad_id"] != df["squad_id"]].copy()

    df["set_restarts_against_total"] = (
        df["set_restarts_against"].fillna(0)
        + df["set_restarts_ruck_against"].fillna(0)
        + df["set_restarts_10m_against"].fillna(0)
    )

    df = df.sort_values(["squad_id", "round_number", "match_id"])
    grouped = df.groupby("squad_id", group_keys=False)

    df["opp_tries_conceded_per_game"] = grouped["tries_against"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["opp_run_metres_conceded_per_game"] = grouped["run_metres_against"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["opp_tackle_breaks_conceded_per_game"] = grouped[
        "tackle_breaks_against"
    ].transform(lambda s: _shift_rolling_mean(s, window))
    df["opp_line_breaks_conceded_per_game"] = grouped[
        "line_breaks_against"
    ].transform(lambda s: _shift_rolling_mean(s, window))
    df["opp_set_restarts_conceded_per_game"] = grouped[
        "set_restarts_against_total"
    ].transform(lambda s: _shift_rolling_mean(s, window))
    df["opp_gldo_conceded_per_game"] = grouped["gldos_against"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["opp_missed_tackles_per_game"] = grouped["missed_tackles"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["opp_time_in_own20_per_game"] = grouped["time_in_own20"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )

    return df


def _compute_team_context_features(
    matches: pd.DataFrame, team_stats: pd.DataFrame
) -> pd.DataFrame:
    """Tier 2: rest days, returning-from-bye flag, ladder position, recent margin."""
    if matches.empty:
        return pd.DataFrame()

    # Build a per-team match log with kickoff times to compute rest days.
    home = matches[
        ["match_id", "round_number", "home_squad_id", "local_start_time_parsed"]
    ].rename(columns={"home_squad_id": "squad_id"})
    away = matches[
        ["match_id", "round_number", "away_squad_id", "local_start_time_parsed"]
    ].rename(columns={"away_squad_id": "squad_id"})
    team_match = pd.concat([home, away], ignore_index=True)
    team_match = team_match.sort_values(["squad_id", "local_start_time_parsed", "round_number"])

    team_match["prev_kickoff"] = team_match.groupby("squad_id")[
        "local_start_time_parsed"
    ].shift(1)
    team_match["days_rest"] = (
        (
            team_match["local_start_time_parsed"]
            - team_match["prev_kickoff"]
        ).dt.total_seconds()
        / 86400.0
    )
    team_match["returning_from_bye"] = (team_match["days_rest"] > 9.0).fillna(False)

    # Margin per match (positive = team won by N pts).
    ts = team_stats[["match_id", "squad_id", "score"]].copy()
    opp_score = ts.rename(columns={"squad_id": "opp_squad_id", "score": "opp_score"})
    margin = ts.merge(opp_score, on="match_id")
    margin = margin[margin["opp_squad_id"] != margin["squad_id"]].copy()
    margin["margin"] = margin["score"] - margin["opp_score"]
    margin = margin[["match_id", "squad_id", "margin"]]

    team_match = team_match.merge(margin, on=["match_id", "squad_id"], how="left")

    # Rolling 3-game margin (leakage-safe via shift).
    team_match = team_match.sort_values(["squad_id", "round_number", "match_id"])
    team_match["team_avg_margin_last_3"] = team_match.groupby("squad_id")[
        "margin"
    ].transform(lambda s: _shift_rolling_mean(s, window=3))

    # Ladder position: cumulative wins minus losses prior to this match.
    team_match["win_prior"] = (team_match["margin"] > 0).astype(int)
    team_match["loss_prior"] = (team_match["margin"] < 0).astype(int)
    team_match["cum_wins"] = team_match.groupby("squad_id")["win_prior"].cumsum().shift(1).fillna(0)
    team_match["cum_losses"] = team_match.groupby("squad_id")["loss_prior"].cumsum().shift(1).fillna(0)
    team_match["team_record_diff"] = team_match["cum_wins"] - team_match["cum_losses"]

    # Ladder rank within each round: dense-rank descending on record_diff.
    team_match["team_ladder_position"] = team_match.groupby("round_number")[
        "team_record_diff"
    ].rank(method="dense", ascending=False)

    return team_match[
        [
            "match_id",
            "squad_id",
            "days_rest",
            "returning_from_bye",
            "team_avg_margin_last_3",
            "team_ladder_position",
        ]
    ]


def _compute_player_features(
    player_stats: pd.DataFrame,
    matches: pd.DataFrame,
    *,
    window: int = DEFAULT_ROLLING_WINDOW,
) -> pd.DataFrame:
    """Tier 3: per-player rolling try/involvement features.

    Returns one row per (match_id, player_id) representing the player's
    PRIOR-history features as of that match.
    """
    if player_stats.empty:
        return pd.DataFrame()

    df = player_stats.sort_values(["player_id", "round_number", "match_id"]).copy()

    # Margin per match for the player's team.
    team_stats_local = (
        df.groupby(["match_id", "squad_id"])["tries"].sum().rename("team_tries_match").reset_index()
    )
    df = df.merge(team_stats_local, on=["match_id", "squad_id"], how="left")

    # Match-level margin via score: derived from player_stats not available;
    # approximate with team try differential. (Full score margin computed in
    # _compute_team_context_features.)
    # Get exact margin from team_stats:
    # We pass through a margin column in the team_stats loader if needed; here
    # we rely on the matches table to get a coarse blowout flag via the
    # team's combined score (computed externally and joined back).

    # is_home computed from home_squad_id stored in player_stats join.
    df["is_home"] = (df["squad_id"] == df["home_squad_id"]).astype(int)
    df["scored_try"] = (df["tries"].fillna(0) > 0).astype(int)

    # Try-involvement = (tries + try_assists) > 0.
    df["try_involvement"] = (
        (df["tries"].fillna(0) + df["try_assists"].fillna(0)) > 0
    ).astype(int)

    # Compute per-player rolling rates.
    grouped = df.groupby("player_id", group_keys=False)

    df["player_try_rate_per_game"] = grouped["scored_try"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["player_try_involvement_pct"] = grouped["try_involvement"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["player_line_breaks_per_game"] = grouped["line_breaks"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["player_tackle_breaks_per_game"] = grouped["tackle_breaks"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["player_run_metres_per_game"] = grouped["run_metres"].transform(
        lambda s: _shift_rolling_mean(s, window)
    )
    df["player_kicks_general_play_per_game"] = grouped[
        "kicks_general_play"
    ].transform(lambda s: _shift_rolling_mean(s, window))
    df["player_runs_from_dummy_half_per_game"] = grouped[
        "runs_dummy_half"
    ].transform(lambda s: _shift_rolling_mean(s, window))

    # Tries per 100 run metres (handle div-by-zero).
    sum_tries = grouped["tries"].transform(
        lambda s: _shift_rolling_sum(s, window)
    )
    sum_rm = grouped["run_metres"].transform(
        lambda s: _shift_rolling_sum(s, window)
    )
    df["player_tries_per_100_run_metres"] = np.where(
        sum_rm > 0, 100.0 * sum_tries / sum_rm, np.nan
    )

    # Home/away try splits.
    df["player_try_rate_at_home"] = (
        df.assign(_h=df["scored_try"].where(df["is_home"] == 1))
        .groupby("player_id")["_h"]
        .transform(lambda s: _shift_rolling_mean(s, window * 2))
    )
    df["player_try_rate_at_away"] = (
        df.assign(_a=df["scored_try"].where(df["is_home"] == 0))
        .groupby("player_id")["_a"]
        .transform(lambda s: _shift_rolling_mean(s, window * 2))
    )

    return df


def _select_starting_players(
    team_lists: pd.DataFrame, player_stats: pd.DataFrame
) -> pd.DataFrame:
    """Identify starting players per match.

    Starters = jersey 1-17. ``team_lists_2026.position`` is 100% blank in the
    DB so we derive position from ``player_stats_2026.position`` when the
    player actually played the match.
    """
    starters = team_lists[team_lists["jersey_number"] <= 17].copy()
    ps_lookup = player_stats[
        ["match_id", "player_id", "position"]
    ].drop_duplicates(subset=["match_id", "player_id"])
    starters = starters.merge(
        ps_lookup, on=["match_id", "player_id"], how="left", suffixes=("", "_played")
    )
    # Prefer player_stats.position (post-match), fall back to scraped_position.
    starters["position_resolved"] = starters["position_played"].where(
        starters["position_played"].notna(), starters["scraped_position"]
    )
    starters["position_code"] = (
        starters["position_resolved"]
        .map(lambda v: POSITION_NAME_TO_CODE.get(v) if isinstance(v, str) else None)
    )
    starters["position_group"] = starters["position_code"].map(POSITION_GROUP)
    return starters[
        [
            "match_id",
            "round_number",
            "squad_id",
            "player_id",
            "jersey_number",
            "position_resolved",
            "position_code",
            "position_group",
        ]
    ]


def _assemble_pack(
    *,
    starters: pd.DataFrame,
    matches: pd.DataFrame,
    team_attack: pd.DataFrame,
    team_defence: pd.DataFrame,
    team_context: pd.DataFrame,
    player_features: pd.DataFrame,
    edge_jersey: pd.DataFrame,
) -> pd.DataFrame:
    """Join all tiers into one row per (match_id, player_id) starter."""
    if starters.empty:
        return starters

    pack = starters.merge(
        matches[
            [
                "match_id",
                "round_number",
                "home_squad_id",
                "away_squad_id",
                "venue_name",
                "local_start_time",
            ]
        ],
        on=["match_id", "round_number"],
        how="left",
        suffixes=("", "_m"),
    )
    pack["opponent_squad_id"] = np.where(
        pack["squad_id"] == pack["home_squad_id"],
        pack["away_squad_id"],
        pack["home_squad_id"],
    )
    pack["is_home"] = (pack["squad_id"] == pack["home_squad_id"]).astype(int)

    # Attach team attack features (player's team perspective)
    attack_cols = [
        "match_id",
        "squad_id",
        "team_tries_per_game",
        "team_avg_score_pg",
        "team_avg_completion_pct",
        "team_run_metres_per_game",
        "team_tackle_breaks_per_game",
        "team_line_breaks_per_game",
        "team_possession_pct",
        "team_set_restarts_per_game",
        "team_gldo_forced_per_game",
        "team_time_in_opp20_per_game",
        "team_tries_per_game_home",
        "team_tries_per_game_away",
    ]
    if not team_attack.empty:
        pack = pack.merge(team_attack[attack_cols], on=["match_id", "squad_id"], how="left")

        # Also attach opponent's own attack stats (their attack vs our defence) —
        # required for expected_opp_tries_in_match.
        opp_attack_cols = ["match_id", "squad_id", "team_tries_per_game"]
        opp_attack = team_attack[opp_attack_cols].rename(
            columns={
                "squad_id": "opponent_squad_id",
                "team_tries_per_game": "opp_tries_per_game",
            }
        )
        pack = pack.merge(opp_attack, on=["match_id", "opponent_squad_id"], how="left")

    # Attach opponent defence features (opponent's perspective)
    defence_cols = [
        "match_id",
        "squad_id",
        "opp_tries_conceded_per_game",
        "opp_run_metres_conceded_per_game",
        "opp_tackle_breaks_conceded_per_game",
        "opp_line_breaks_conceded_per_game",
        "opp_set_restarts_conceded_per_game",
        "opp_gldo_conceded_per_game",
        "opp_missed_tackles_per_game",
        "opp_time_in_own20_per_game",
    ]
    if not team_defence.empty:
        opp_defence = team_defence[defence_cols].rename(columns={"squad_id": "opponent_squad_id"})
        pack = pack.merge(opp_defence, on=["match_id", "opponent_squad_id"], how="left")

        # Also attach the player's OWN team's defence (their tries conceded) —
        # required for expected_opp_tries_in_match.
        team_def_cols = ["match_id", "squad_id", "opp_tries_conceded_per_game"]
        team_def = team_defence[team_def_cols].rename(
            columns={"opp_tries_conceded_per_game": "team_tries_conceded_per_game"}
        )
        pack = pack.merge(team_def, on=["match_id", "squad_id"], how="left")

    # Attach team context (rest days, ladder)
    if not team_context.empty:
        ctx = team_context.rename(
            columns={
                "days_rest": "team_days_rest",
                "returning_from_bye": "team_returning_from_bye",
            }
        )
        pack = pack.merge(ctx, on=["match_id", "squad_id"], how="left")

        opp_ctx = team_context.rename(
            columns={
                "squad_id": "opponent_squad_id",
                "days_rest": "opp_days_rest",
                "returning_from_bye": "opp_returning_from_bye",
                "team_avg_margin_last_3": "opp_avg_margin_last_3",
                "team_ladder_position": "opp_ladder_position",
            }
        )
        pack = pack.merge(
            opp_ctx, on=["match_id", "opponent_squad_id"], how="left"
        )

    # Attach player features
    player_cols = [
        "match_id",
        "player_id",
        "player_try_rate_per_game",
        "player_try_involvement_pct",
        "player_line_breaks_per_game",
        "player_tackle_breaks_per_game",
        "player_run_metres_per_game",
        "player_kicks_general_play_per_game",
        "player_runs_from_dummy_half_per_game",
        "player_tries_per_100_run_metres",
        "player_try_rate_at_home",
        "player_try_rate_at_away",
    ]
    if not player_features.empty:
        # player_features is built from prior-match stats; the row whose
        # match_id matches the upcoming match is the projected value at that
        # match. We need to keep only one row per (match_id, player_id).
        pf = player_features[player_cols].drop_duplicates(subset=["match_id", "player_id"])
        pack = pack.merge(pf, on=["match_id", "player_id"], how="left")

    # Edge / jersey breakdowns — both team attack pct and opponent concede.
    if not edge_jersey.empty:
        team_edge_cols = [
            "match_id",
            "squad_id",
            "team_tries_pct_left_edge",
            "team_tries_pct_middle",
            "team_tries_pct_right_edge",
            "team_tries_concentration_index",
        ]
        team_edge_cols = [c for c in team_edge_cols if c in edge_jersey.columns]
        pack = pack.merge(
            edge_jersey[team_edge_cols], on=["match_id", "squad_id"], how="left"
        )

        opp_edge_cols = [
            "match_id",
            "squad_id",
            "opp_tries_conceded_pct_left_edge",
            "opp_tries_conceded_pct_middle",
            "opp_tries_conceded_pct_right_edge",
        ] + [f"opp_tries_conceded_by_jersey_{j}" for j in JERSEY_SLOTS]
        opp_edge_cols = [c for c in opp_edge_cols if c in edge_jersey.columns]
        opp_edge = edge_jersey[opp_edge_cols].rename(
            columns={"squad_id": "opponent_squad_id"}
        )
        pack = pack.merge(
            opp_edge, on=["match_id", "opponent_squad_id"], how="left"
        )

    return pack


def _compute_composite_features(pack: pd.DataFrame) -> pd.DataFrame:
    """Tier 5 cross products + amplifier prerequisites."""
    if pack.empty:
        return pack

    p = pack.copy()

    # Expected team / opponent tries — blend self attack with opp defence.
    p["expected_team_tries_in_match"] = 0.5 * (
        p["team_tries_per_game"].fillna(0) + p["opp_tries_conceded_per_game"].fillna(0)
    )
    # For opponent's expected tries we need opp's own attack + our defence —
    # not directly available without re-joining; approximate with
    # opp_tries_conceded inversed and team defence. For now use a coarse
    # proxy: opponent's average score / 5 (tries-per-point ~0.2).
    # Better: derive from opp's team_tries_per_game (need self-join).
    # We'll attach via a follow-up join below.

    # Pace index (z-scored within R<=N matches; reuse global means/stds)
    for col, alias in [
        ("team_line_breaks_per_game", "lb"),
        ("team_tackle_breaks_per_game", "tb"),
        ("team_possession_pct", "po"),
    ]:
        if col in p.columns:
            mu = p[col].mean()
            sd = p[col].std(ddof=0)
            p[f"_z_{alias}"] = (p[col] - mu) / sd if sd > 0 else 0.0
    p["team_pace_index"] = (
        p.get("_z_lb", 0.0) + p.get("_z_tb", 0.0) + p.get("_z_po", 0.0)
    )

    # Opponent's pace resistance — high values = good at slowing opponents.
    # Proxy from opp_tackle_breaks_conceded (lower is better).
    if "opp_tackle_breaks_conceded_per_game" in p.columns:
        mu = p["opp_tackle_breaks_conceded_per_game"].mean()
        sd = p["opp_tackle_breaks_conceded_per_game"].std(ddof=0)
        p["opp_pace_resistance"] = -((p["opp_tackle_breaks_conceded_per_game"] - mu) / sd) if sd > 0 else 0.0
    else:
        p["opp_pace_resistance"] = 0.0

    # Repeat-set pressure: z(set_restarts) + z(gldo) for both sides.
    for col, alias in [
        ("team_set_restarts_per_game", "team_sr"),
        ("team_gldo_forced_per_game", "team_gldo"),
        ("opp_set_restarts_conceded_per_game", "opp_sr"),
        ("opp_gldo_conceded_per_game", "opp_gldo"),
    ]:
        if col in p.columns:
            mu = p[col].mean()
            sd = p[col].std(ddof=0)
            p[f"_z_{alias}"] = (p[col] - mu) / sd if sd > 0 else 0.0
    p["team_repeat_set_intensity"] = (
        p.get("_z_team_sr", 0.0) + p.get("_z_team_gldo", 0.0)
    )
    p["opp_pressure_index"] = (
        p.get("_z_opp_sr", 0.0) + p.get("_z_opp_gldo", 0.0)
    )
    p["repeat_set_pressure_score"] = (
        p["team_repeat_set_intensity"] * p["opp_pressure_index"]
    )

    # Field position score
    if "team_time_in_opp20_per_game" in p.columns and "opp_time_in_own20_per_game" in p.columns:
        denom = p["opp_time_in_own20_per_game"].replace(0, np.nan)
        p["field_position_score"] = p["team_time_in_opp20_per_game"] / denom
    else:
        p["field_position_score"] = np.nan

    # Rest advantage
    p["rest_diff_days"] = (
        p.get("team_days_rest", 0).fillna(0) - p.get("opp_days_rest", 0).fillna(0)
    )
    p["rest_advantage_factor"] = 1.0
    p.loc[p["rest_diff_days"] >= 2, "rest_advantage_factor"] = 1.05
    p.loc[p["rest_diff_days"] <= -2, "rest_advantage_factor"] = 0.95
    p.loc[
        (p.get("team_returning_from_bye", False) == True)
        & (p.get("opp_returning_from_bye", False) == False),
        "rest_advantage_factor",
    ] = 1.10

    # Pace mismatch
    p["pace_mismatch_score"] = p["team_pace_index"] - p["opp_pace_resistance"]

    # expected_opp_tries: blend opponent's recent attack with player's team
    # defence (mirror of expected_team_tries).
    league_avg_tries = (
        p["team_tries_per_game"].mean() if "team_tries_per_game" in p.columns else 4.0
    )
    opp_attack = p.get("opp_tries_per_game", pd.Series(league_avg_tries, index=p.index)).fillna(league_avg_tries)
    team_def = p.get(
        "team_tries_conceded_per_game", pd.Series(league_avg_tries, index=p.index)
    ).fillna(league_avg_tries)
    p["expected_opp_tries_in_match"] = 0.5 * (opp_attack + team_def)

    p["expected_match_total_tries"] = (
        p["expected_team_tries_in_match"] + p["expected_opp_tries_in_match"]
    )
    p["expected_match_margin_tries"] = (
        p["expected_team_tries_in_match"] - p["expected_opp_tries_in_match"]
    )

    # Effective margin combines expected-tries margin with team strength
    # differential (recent point margin avg). Captures blowouts where defences
    # look similar (so expected_tries margin is small) but ONE team has been
    # winning by 15+ recently. Converts points to try-equivalents at ~6 pts/try.
    if "team_avg_margin_last_3" in p.columns and "opp_avg_margin_last_3" in p.columns:
        strength_diff_pts = p["team_avg_margin_last_3"].fillna(0) - p[
            "opp_avg_margin_last_3"
        ].fillna(0)
        strength_diff_tries = strength_diff_pts / 6.0
        p["effective_match_margin_tries"] = 0.5 * p["expected_match_margin_tries"] + 0.5 * strength_diff_tries
    else:
        p["effective_match_margin_tries"] = p["expected_match_margin_tries"]

    p["blowout_risk_flag"] = pd.cut(
        p["effective_match_margin_tries"].abs(),
        bins=[-np.inf, 1.0, 2.0, np.inf],
        labels=["LOW", "MED", "HIGH"],
    )

    # Edge × edge cross products. Player's team attack share × opponent's
    # concede share for the SAME labelled edge (left vs left etc — the data
    # is keyed by the attacker's jersey perspective in both cases).
    edge_pairs = (
        ("left", "team_tries_pct_left_edge", "opp_tries_conceded_pct_left_edge"),
        ("middle", "team_tries_pct_middle", "opp_tries_conceded_pct_middle"),
        ("right", "team_tries_pct_right_edge", "opp_tries_conceded_pct_right_edge"),
    )
    for edge, att_col, def_col in edge_pairs:
        if att_col in p.columns and def_col in p.columns:
            p[f"edge_matchup_score_v2_{edge}"] = (
                p[att_col].fillna(0) * p[def_col].fillna(0)
            )
        else:
            p[f"edge_matchup_score_v2_{edge}"] = np.nan

    # jersey_matchup_score: for each player, normalised vulnerability of
    # the slot they occupy. Range [0, 1] where 1 = worst-conceded jersey.
    jersey_concede_cols = [f"opp_tries_conceded_by_jersey_{j}" for j in JERSEY_SLOTS]
    available = [c for c in jersey_concede_cols if c in p.columns]
    if available:
        row_max = p[available].max(axis=1).replace(0, np.nan)
        own_jersey_concede = pd.Series(np.nan, index=p.index)
        for j in JERSEY_SLOTS:
            col = f"opp_tries_conceded_by_jersey_{j}"
            if col in p.columns:
                mask = p["jersey_number"] == j
                own_jersey_concede.loc[mask] = p.loc[mask, col]
        p["jersey_matchup_score"] = (own_jersey_concede / row_max).clip(0, 1)
    else:
        p["jersey_matchup_score"] = np.nan

    # Drop helper z columns
    p = p[[c for c in p.columns if not c.startswith("_z_")]]
    return p


def _attach_market_signal_placeholders(pack: pd.DataFrame) -> pd.DataFrame:
    """Tier 4 placeholders. Filled at brief-time by Trend Researcher agent."""
    if pack.empty:
        return pack
    for col in (
        "market_match_total_tries_line",
        "market_devigged_home_win_pct",
        "player_odds_spread_pct",
        "player_line_movement_pp",
    ):
        if col not in pack.columns:
            pack[col] = np.nan
    return pack
