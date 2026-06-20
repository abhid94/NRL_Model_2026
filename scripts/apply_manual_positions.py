"""Manual position override for the upcoming (unplayed) round — the live-money gate.

For settled rounds, realized positions come from player_stats
(scripts/backfill_positions_from_player_stats.py). For the UPCOMING round, realized
positions don't exist yet and the nrl.com scrape may miss, so this provides a
human-confirmed override: it reads a hand-checked CSV and UPSERTs scraped_position
into team_lists_{year}, printing a DIFF REPORT of every starter (jersey 1-13)
whose position differs from the naive jersey guess — so a scrape miss never
silently becomes a jersey default for a player whose deployment matters.

Workflow each week:
    1. Pull team lists (weekly pipeline / scraper) so team_lists_{year} has the round.
    2. python3 scripts/apply_manual_positions.py --round 15 --template   # writes a CSV to edit
    3. Edit data/manual_overrides/positions_2026_R15.csv (fix any wrong positions)
    4. python3 scripts/apply_manual_positions.py --round 15              # applies + diff report

CSV columns: squad_name, jersey_number, position  (position = nrl.com-style label,
e.g. "Five-Eighth", "Second Row", "Interchange")
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import DB_PATH, position_code_from_label, position_from_jersey
from src.db import get_connection

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("manual_positions")

OVERRIDE_DIR = Path("data/manual_overrides")


def _csv_path(year: int, round_number: int) -> Path:
    return OVERRIDE_DIR / f"positions_{year}_R{round_number}.csv"


def write_template(conn, year: int, round_number: int) -> Path:
    """Write an editable CSV of the round's current team lists + jersey-guess positions."""
    df = pd.read_sql_query(
        f"""SELECT squad_name, jersey_number, player_name, scraped_position
            FROM team_lists_{year} WHERE round_number = ?
            ORDER BY squad_name, jersey_number""",
        conn, params=(round_number,),
    )
    if df.empty:
        raise SystemExit(f"No team_lists_{year} rows for round {round_number} — pull team lists first.")
    df["jersey_guess"] = df["jersey_number"].apply(lambda j: position_from_jersey(int(j)).label)
    # Pre-fill 'position' with the current scrape, else the jersey guess, for editing
    df["position"] = df["scraped_position"].where(
        df["scraped_position"].notna() & (df["scraped_position"] != ""), df["jersey_guess"]
    )
    OVERRIDE_DIR.mkdir(parents=True, exist_ok=True)
    path = _csv_path(year, round_number)
    df[["squad_name", "jersey_number", "player_name", "jersey_guess", "position"]].to_csv(
        path, index=False
    )
    LOGGER.info("Wrote editable template: %s (%d rows). Edit the 'position' column, then apply.",
                path, len(df))
    return path


def _resolve_squad_ids(conn) -> dict[str, int]:
    teams = pd.read_sql_query(
        "SELECT squad_id, squad_name, squad_nickname, squad_code FROM teams", conn
    )
    lookup: dict[str, int] = {}
    for _, t in teams.iterrows():
        for key in (t["squad_name"], t["squad_nickname"], t["squad_code"]):
            if key:
                lookup[str(key).strip().lower()] = int(t["squad_id"])
    return lookup


def apply_overrides(conn, year: int, round_number: int, dry_run: bool) -> dict:
    path = _csv_path(year, round_number)
    if not path.exists():
        raise SystemExit(f"No override file {path} — run with --template first.")

    squad_lookup = _resolve_squad_ids(conn)
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    diffs, unmapped, applied = [], [], 0
    for row in rows:
        squad_key = str(row["squad_name"]).strip().lower()
        squad_id = squad_lookup.get(squad_key)
        jersey = int(row["jersey_number"])
        position = str(row["position"]).strip()
        if not position:
            continue
        if squad_id is None:
            unmapped.append(row["squad_name"])
            continue
        if position_code_from_label(position) is None:
            LOGGER.warning("Unmapped position label '%s' (%s #%d)", position, row["squad_name"], jersey)

        # Diff report for starters (jersey 1-13) vs the jersey guess
        if jersey <= 13:
            guess = position_from_jersey(jersey).label
            if position_code_from_label(position) != position_code_from_label(guess):
                diffs.append((row["squad_name"], jersey, row.get("player_name", ""), guess, position))

        if not dry_run:
            conn.execute(
                f"""UPDATE team_lists_{year} SET scraped_position = ?
                    WHERE round_number = ? AND squad_id = ? AND jersey_number = ?""",
                (position, round_number, squad_id, jersey),
            )
            applied += 1

    if not dry_run:
        conn.commit()

    print("\n=== STARTER POSITION DIFFS (override vs jersey guess — CONFIRM THESE) ===")
    if diffs:
        for squad, jersey, name, guess, pos in diffs:
            print(f"  {squad:<28s} #{jersey:<2d} {name:<22s} jersey-guess={guess:<12s} -> {pos}")
    else:
        print("  (none — all starters match the jersey guess)")
    if unmapped:
        LOGGER.warning("Could not resolve squads: %s", sorted(set(unmapped)))
    LOGGER.info("%s %d overrides for %d Round %d",
                "Would apply" if dry_run else "Applied", applied, year, round_number)
    return {"applied": applied, "diffs": len(diffs), "unmapped": sorted(set(unmapped))}


def main() -> None:
    p = argparse.ArgumentParser(description="Manual position override for a round")
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--year", type=int, default=2026)
    p.add_argument("--template", action="store_true", help="Write an editable CSV template and exit")
    p.add_argument("--dry-run", action="store_true", help="Show diffs without writing")
    args = p.parse_args()

    conn = get_connection(DB_PATH)
    try:
        if args.template:
            write_template(conn, args.year, args.round)
        else:
            apply_overrides(conn, args.year, args.round, args.dry_run)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
