#!/usr/bin/env python3
"""Build the 2026 matchup feature pack and persist it as parquet.

Usage::

    python3 scripts/build_matchup_pack_2026.py --as-of-round 11
    python3 scripts/build_matchup_pack_2026.py --as-of-round 11 --out custom_path.parquet

Default output: ``data/feature_store/matchup_pack_2026_r1_r10.parquet``.

The script is a thin orchestration shell around
``src.reporting.matchup_pack.build_matchup_pack``. All feature engineering
lives in the library so retro back-tests and the brief generator can call
the same function.
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reporting.matchup_pack import build_matchup_pack  # noqa: E402

DEFAULT_DB = ROOT / "data" / "nrl_data.db"
DEFAULT_OUT = ROOT / "data" / "feature_store" / "matchup_pack_2026_r1_r10.parquet"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--as-of-round",
        type=int,
        default=11,
        help="Build features projecting FOR this round (default: 11)",
    )
    p.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help=f"Path to nrl_data.db (default: {DEFAULT_DB})",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output parquet path (default: {DEFAULT_OUT})",
    )
    p.add_argument(
        "--window",
        type=int,
        default=5,
        help="Rolling window size for team/player aggregates (default: 5)",
    )
    p.add_argument(
        "--verbose", "-v", action="store_true", help="Set log level to DEBUG"
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("build_matchup_pack")

    if not args.db.exists():
        logger.error("DB not found at %s", args.db)
        return 2

    args.out.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Building matchup pack: as_of_round=%d window=%d", args.as_of_round, args.window)
    with sqlite3.connect(str(args.db)) as conn:
        pack = build_matchup_pack(conn, as_of_round=args.as_of_round, window=args.window)

    if pack.empty:
        logger.error("Pack is empty — nothing to persist.")
        return 3

    # blowout_risk_flag is a Categorical with NaN; convert to object for parquet.
    if "blowout_risk_flag" in pack.columns:
        pack["blowout_risk_flag"] = pack["blowout_risk_flag"].astype("object")

    pack.to_parquet(args.out, index=False)
    logger.info("Wrote %d rows × %d cols to %s", len(pack), pack.shape[1], args.out)

    rounds = pack["round_number"].value_counts().sort_index()
    logger.info("Rows per round:")
    for r, n in rounds.items():
        logger.info("  R%02d: %d", r, n)

    coverage_cols = [
        "team_tries_per_game",
        "opp_tries_conceded_per_game",
        "player_try_rate_per_game",
        "expected_match_total_tries",
        "team_pace_index",
        "blowout_risk_flag",
    ]
    logger.info("Coverage (non-null) for late rounds:")
    late = pack[pack["round_number"] >= 5]
    for c in coverage_cols:
        if c in pack.columns:
            cov = late[c].notna().mean()
            logger.info("  %s: %.1f%%", c, cov * 100)

    return 0


if __name__ == "__main__":
    sys.exit(main())
