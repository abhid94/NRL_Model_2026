"""Backfill realized positions into team_lists_{year}.scraped_position.

team_lists_{year}.position / .scraped_position are 100% empty (the LeagueUnlimited
scraper never captured positions), so every downstream position falls back to a
static jersey->position guess — the root cause of the position errors in the HTML
deliverables. For SETTLED rounds, player_stats_{year}.position holds the realized
deployment (Fullback / Second Row / Interchange / ...), which is exactly correct.

This script copies that realized position into scraped_position for settled rounds
only, so historical feature builds and briefs show the true position. The
feature-store override (feature_store.py) then maps it to a code via the robust
position_code_from_label normalizer.

LEAKAGE NOTE: this is safe — it only touches rounds that have already been played
(the position was known pre-match in reality), and the feature builder uses
.shift(1) so a round's own player_stats never leak into that round's features.
Never run this for the upcoming (unplayed) round — use the manual-override path
(scripts/apply_manual_positions.py) for that.

Usage:
    python3 scripts/backfill_positions_from_player_stats.py --year 2026 --dry-run
    python3 scripts/backfill_positions_from_player_stats.py --year 2026
    python3 scripts/backfill_positions_from_player_stats.py --year 2026 --max-round 14
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import DB_PATH, position_code_from_label
from src.db import get_connection

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("backfill_positions")


def _settled_rounds(conn, year: int) -> list[int]:
    rows = conn.execute(
        f"""SELECT DISTINCT m.round_number
            FROM player_stats_{year} ps JOIN matches_{year} m ON ps.match_id = m.match_id
            WHERE ps.position IS NOT NULL AND ps.position != ''
            ORDER BY m.round_number"""
    ).fetchall()
    return [r[0] for r in rows]


def backfill(conn, year: int, max_round: int | None, dry_run: bool) -> dict:
    """Copy realized player_stats positions into team_lists scraped_position."""
    tl = f"team_lists_{year}"
    ps = f"player_stats_{year}"

    round_clause = "" if max_round is None else f"AND tl.round_number <= {int(max_round)}"

    # Preview: how many rows would change, and an unmapped-label report
    preview = pd.read_sql_query(
        f"""
        SELECT tl.round_number, tl.player_name, tl.jersey_number,
               tl.scraped_position AS current_pos, ps.position AS realized_pos
        FROM {tl} tl
        JOIN {ps} ps ON tl.match_id = ps.match_id AND tl.player_id = ps.player_id
        WHERE ps.position IS NOT NULL AND ps.position != ''
          AND (tl.scraped_position IS NULL OR tl.scraped_position != ps.position)
          {round_clause}
        """,
        conn,
    )

    # Sanity: every realized label must map to a known code (else it would silently
    # fall back to the jersey guess downstream).
    unmapped = sorted({
        p for p in preview["realized_pos"].unique()
        if position_code_from_label(p) is None
    })
    if unmapped:
        LOGGER.warning("Position labels with NO code mapping (add to POSITION_LABEL_TO_CODE): %s",
                       unmapped)

    by_round = preview.groupby("round_number").size().to_dict()
    LOGGER.info("Rows to backfill by round: %s", by_round)
    LOGGER.info("Total rows to backfill: %d", len(preview))

    if dry_run:
        LOGGER.info("DRY RUN — no changes written.")
        return {"updated": 0, "rows_to_update": len(preview), "unmapped": unmapped}

    cur = conn.execute(
        f"""
        UPDATE {tl}
        SET scraped_position = (
            SELECT ps.position FROM {ps} ps
            WHERE ps.match_id = {tl}.match_id AND ps.player_id = {tl}.player_id
              AND ps.position IS NOT NULL AND ps.position != ''
        )
        WHERE EXISTS (
            SELECT 1 FROM {ps} ps
            WHERE ps.match_id = {tl}.match_id AND ps.player_id = {tl}.player_id
              AND ps.position IS NOT NULL AND ps.position != ''
        )
        {round_clause.replace('tl.', tl + '.')}
        """
    )
    conn.commit()
    LOGGER.info("Updated %d rows in %s", cur.rowcount, tl)
    return {"updated": cur.rowcount, "rows_to_update": len(preview), "unmapped": unmapped}


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill realized positions into team_lists")
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--max-round", type=int, default=None,
                        help="Only backfill rounds <= this (default: all settled rounds)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    conn = get_connection(DB_PATH)
    try:
        settled = _settled_rounds(conn, args.year)
        LOGGER.info("Settled rounds with realized positions in %d: %s", args.year, settled)
        backfill(conn, args.year, args.max_round, args.dry_run)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
