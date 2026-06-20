#!/usr/bin/env python3
"""Generate the round's matchup brief HTML.

Usage::

    python3 scripts/generate_matchup_brief.py --round 11
    python3 scripts/generate_matchup_brief.py --round 11 --predictions PATH --out OUT.html
    python3 scripts/generate_matchup_brief.py --round 10 --as-of 10  # retro (use through-R9 pack)

Reads ``data/feature_store/matchup_pack_2026_r1_r10.parquet`` (or the file
passed via ``--pack``) and the latest ``predictions_2026_R{N}_*.csv`` in
``data/backtest_results/prediction_logs/``. Writes the HTML to
``data/backtest_results/matchup_brief_R{N}.html`` unless overridden.
"""

from __future__ import annotations

import argparse
import glob
import logging
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reporting.brief_html import render_matchup_brief  # noqa: E402
from src.reporting.matchup_pack import build_matchup_pack  # noqa: E402

DEFAULT_DB = ROOT / "data" / "nrl_data.db"
DEFAULT_PACK = ROOT / "data" / "feature_store" / "matchup_pack_2026_r1_r10.parquet"
PREDICTION_DIR = ROOT / "data" / "backtest_results" / "prediction_logs"


def _latest_predictions(round_number: int) -> Path:
    pattern = str(PREDICTION_DIR / f"predictions_2026_R{round_number:02d}_*.csv")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No predictions found for round {round_number} (pattern: {pattern})"
        )
    return Path(matches[-1])


def _team_lookup_from_db(db_path: Path) -> dict[int, str]:
    if not db_path.exists():
        return {}
    with sqlite3.connect(str(db_path)) as conn:
        df = pd.read_sql_query(
            "SELECT squad_id, squad_nickname, squad_name FROM teams", conn
        )
    return {int(r.squad_id): str(r.squad_nickname or r.squad_name) for r in df.itertuples(index=False)}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--round", type=int, required=True, help="Round number to generate the brief for")
    p.add_argument(
        "--as-of",
        type=int,
        default=None,
        help="Optional retro mode: build pack using only data through this round - 1 "
        "and render brief for --round. Defaults to --round + 1 (= include round in pack)",
    )
    p.add_argument("--pack", type=Path, default=DEFAULT_PACK, help="Path to pre-built pack parquet")
    p.add_argument("--predictions", type=Path, default=None, help="Override predictions CSV path")
    p.add_argument("--db", type=Path, default=DEFAULT_DB, help="Path to nrl_data.db (for team-name lookup)")
    p.add_argument("--out", type=Path, default=None, help="Override output HTML path")
    p.add_argument("--build-pack", action="store_true", help="Rebuild pack from DB (use for retro)")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("generate_matchup_brief")

    if args.build_pack or not args.pack.exists():
        as_of = args.as_of if args.as_of is not None else args.round + 1
        logger.info("Building pack from DB (as_of_round=%d)", as_of)
        with sqlite3.connect(str(args.db)) as conn:
            pack = build_matchup_pack(conn, as_of_round=as_of)
    else:
        logger.info("Loading pack from %s", args.pack)
        pack = pd.read_parquet(args.pack)

    pred_path = args.predictions or _latest_predictions(args.round)
    logger.info("Loading predictions from %s", pred_path)
    predictions = pd.read_csv(pred_path)

    out = args.out or ROOT / "data" / "backtest_results" / f"matchup_brief_R{args.round:02d}.html"

    teams_lookup = _team_lookup_from_db(args.db)

    written = render_matchup_brief(
        round_number=args.round,
        pack_df=pack,
        predictions_df=predictions,
        output_path=out,
        teams_lookup=teams_lookup,
    )
    logger.info("Brief written to %s (%d bytes)", written, written.stat().st_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
