"""Build a PROVISIONAL team list for an upcoming round from the odds player set.

When official team lists aren't published yet but the round is imminent (and the
bookmakers have already priced ATS markets), this constructs provisional
team_lists_{year} rows from:
  * the player set the books are pricing (bookmaker_odds_{year} for the round), and
  * each player's LAST-KNOWN squad / jersey / position from player_stats_{year}.

This lets the card generator run before official lists drop. It is an APPROXIMATION
(last-known deployment, may include rested/dropped players, misses late changes), so
the rows are clearly provisional and MUST be overwritten by the real scrape +
manual gate once official lists publish. The HTML card carries the "provisional"
caveat.

Usage:
    python3 scripts/build_provisional_teamlist_2026.py --round 15
    python3 scripts/build_provisional_teamlist_2026.py --round 15 --dry-run
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import DB_PATH
from src.db import get_connection

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("provisional_teamlist")


def build(conn, year: int, round_number: int, dry_run: bool) -> dict:
    # 1. Players the books are pricing for this round (the lineup proxy)
    priced = pd.read_sql_query(
        f"""SELECT DISTINCT bo.match_id, bo.player_id
            FROM bookmaker_odds_{year} bo JOIN matches_{year} m ON bo.match_id = m.match_id
            WHERE m.round_number = ? AND bo.player_id IS NOT NULL""",
        conn, params=(round_number,),
    )
    if priced.empty:
        raise SystemExit(f"No odds for round {round_number} — pull odds first.")

    # 2. Each player's last-known squad / jersey / position (most recent appearance)
    last_known = pd.read_sql_query(
        f"""
        WITH ranked AS (
          SELECT ps.player_id, ps.squad_id, ps.jumper_number AS jersey_number, ps.position,
                 ROW_NUMBER() OVER (PARTITION BY ps.player_id ORDER BY m.round_number DESC) rn
          FROM player_stats_{year} ps JOIN matches_{year} m ON ps.match_id = m.match_id
          WHERE m.round_number < ?
        )
        SELECT player_id, squad_id, jersey_number, position FROM ranked WHERE rn = 1
        """,
        conn, params=(round_number,),
    )
    names = pd.read_sql_query(
        f"SELECT player_id, display_name FROM players_{year}", conn
    )
    match_squads = pd.read_sql_query(
        f"SELECT match_id, home_squad_id, away_squad_id FROM matches_{year} WHERE round_number = ?",
        conn, params=(round_number,),
    )

    df = (priced.merge(last_known, on="player_id", how="inner")
                .merge(names, on="player_id", how="left")
                .merge(match_squads, on="match_id", how="left"))
    skipped_no_history = len(priced) - df["player_id"].nunique()

    # Keep only players whose last-known squad is actually in this match (sanity)
    df = df[(df["squad_id"] == df["home_squad_id"]) | (df["squad_id"] == df["away_squad_id"])].copy()

    # 3. Dedupe (squad, jersey): keep most-recent holder; bump collisions to reserves (>=18)
    df = df.sort_values(["match_id", "squad_id", "jersey_number"])
    rows = []
    seen: dict[tuple[int, int], bool] = {}
    next_reserve: dict[int, int] = {}
    for _, r in df.iterrows():
        squad = int(r["squad_id"]); jersey = int(r["jersey_number"])
        if (squad, jersey) in seen:
            jersey = next_reserve.get(squad, 18)
            while (squad, jersey) in seen:
                jersey += 1
            next_reserve[squad] = jersey + 1
        seen[(squad, jersey)] = True
        rows.append({
            "round_number": round_number, "match_id": int(r["match_id"]),
            "squad_id": squad, "squad_name": "", "player_name": r.get("display_name") or "",
            "player_id": int(r["player_id"]), "jersey_number": jersey,
            "position": "", "scraped_position": r.get("position") or "",
        })
    out = pd.DataFrame(rows)

    LOGGER.info("Provisional R%d: %d players (%d priced, %d skipped no-history)",
                round_number, len(out), len(priced), skipped_no_history)
    if dry_run:
        LOGGER.info("DRY RUN — no rows written. Sample:")
        print(out[["player_name", "squad_id", "jersey_number", "scraped_position"]].head(12).to_string(index=False))
        return {"rows": len(out), "written": 0}

    # 4. UPSERT into team_lists (PK: round_number, squad_id, jersey_number)
    conn.execute(f"DELETE FROM team_lists_{year} WHERE round_number = ?", (round_number,))
    out.to_sql(f"team_lists_{year}", conn, if_exists="append", index=False)
    conn.commit()
    LOGGER.info("Wrote %d provisional rows to team_lists_%d for round %d (PROVISIONAL — "
                "overwrite with the official scrape + manual gate when published).",
                len(out), year, round_number)
    return {"rows": len(out), "written": len(out)}


def main() -> None:
    p = argparse.ArgumentParser(description="Build provisional team list from odds")
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--year", type=int, default=2026)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    conn = get_connection(DB_PATH)
    try:
        build(conn, args.year, args.round, args.dry_run)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
