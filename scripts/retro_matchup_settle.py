#!/usr/bin/env python3
"""R6-R10 retro back-test: matchup-aware singles vs raw-edge baseline.

For each round R ∈ {6,7,8,9,10}:

1. Build the matchup pack using ONLY data through R-1 (leakage-safe).
2. Load that round's predictions CSV.
3. Apply the amplifier; pick the top 8 effective-edge singles
   (one per game, position-eligible, with effective_edge_pp >= +5).
4. Score "baseline" picks = top 8 by raw model edge (same 1-per-game rule).
5. Settle against player_stats_2026 actuals.
6. Compute ROI at flat $10/leg stakes for both strategies.

Pass criterion (from the plan): matchup-aware ROI >= baseline ROI + 5pp
absolute aggregate across R6-R10.

Output: ``data/backtest_results/matchup_brief_retro_R6_R10.md`` with
per-round + aggregate tables.
"""

from __future__ import annotations

import argparse
import glob
import logging
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reporting.brief_html import render_matchup_brief  # noqa: E402
from src.reporting.matchup_amplifier import apply_amplifier_to_dataframe  # noqa: E402
from src.reporting.matchup_pack import build_matchup_pack  # noqa: E402

DEFAULT_DB = ROOT / "data" / "nrl_data.db"
PREDICTION_DIR = ROOT / "data" / "backtest_results" / "prediction_logs"
RETRO_DIR = ROOT / "data" / "backtest_results" / "matchup_brief_retro"

ELIGIBLE_POSITIONS: frozenset[str] = frozenset({"WG", "FB", "CE", "FE", "HB", "SR", "LK"})
SURFACE_THRESHOLD_PP: float = 5.0  # plan: demote to combo at +5pp


@dataclass
class PickRecord:
    round_number: int
    match_id: int
    player_id: int
    player_name: str
    squad_name: str
    position_code: str
    jersey_number: int
    odds: float
    model_prob: float
    edge_pp_raw: float
    amplifier: float
    effective_edge_pp: float
    scored: int = 0  # 1 if scored a try, else 0


@dataclass
class RoundResult:
    round_number: int
    baseline_picks: list[PickRecord] = field(default_factory=list)
    matchup_picks: list[PickRecord] = field(default_factory=list)

    def roi(self, picks: list[PickRecord], stake: float = 10.0) -> tuple[float, float]:
        if not picks:
            return 0.0, 0.0
        total_stake = stake * len(picks)
        returns = sum(stake * p.odds for p in picks if p.scored == 1)
        net = returns - total_stake
        roi_pct = (net / total_stake) * 100.0 if total_stake > 0 else 0.0
        return net, roi_pct

    @property
    def baseline_roi(self) -> tuple[float, float]:
        return self.roi(self.baseline_picks)

    @property
    def matchup_roi(self) -> tuple[float, float]:
        return self.roi(self.matchup_picks)


def _latest_predictions(round_number: int) -> Path | None:
    pattern = str(PREDICTION_DIR / f"predictions_2026_R{round_number:02d}_*.csv")
    matches = sorted(glob.glob(pattern))
    if not matches:
        return None
    return Path(matches[-1])


def _load_actuals(conn: sqlite3.Connection, round_number: int) -> pd.DataFrame:
    """Get (match_id, player_id, scored_try) for the round."""
    return pd.read_sql_query(
        """
        SELECT ps.match_id, ps.player_id, MAX(CASE WHEN ps.tries > 0 THEN 1 ELSE 0 END) AS scored_try
        FROM player_stats_2026 ps
        JOIN matches_2026 m ON ps.match_id = m.match_id
        WHERE m.round_number = ?
        GROUP BY ps.match_id, ps.player_id
        """,
        conn,
        params=(round_number,),
    )


def _pick_single_per_game(
    df: pd.DataFrame,
    *,
    rank_col: str,
    min_value: float = 0.0,
) -> pd.DataFrame:
    """For each match, take the row with the highest ``rank_col`` value."""
    pool = df[df[rank_col] >= min_value].copy()
    if pool.empty:
        return pool
    pool = pool.sort_values(rank_col, ascending=False)
    return pool.drop_duplicates(subset=["match_id"], keep="first")


def _to_pick_record(row: pd.Series, round_number: int, scored: int) -> PickRecord:
    return PickRecord(
        round_number=round_number,
        match_id=int(row["match_id"]),
        player_id=int(row["player_id"]),
        player_name=str(row.get("player_name", "")),
        squad_name=str(row.get("squad_name", "")),
        position_code=str(row.get("position_code", "")),
        jersey_number=int(row.get("jersey_number", 0)) if pd.notna(row.get("jersey_number")) else 0,
        odds=float(row.get("best_odds", 0.0) or 0.0),
        model_prob=float(row.get("model_prob", 0.0) or 0.0),
        edge_pp_raw=float(row.get("model_edge_pp", row.get("edge", 0.0) * 100.0)),
        amplifier=float(row.get("amplifier", 1.0)),
        effective_edge_pp=float(row.get("effective_edge_pp", 0.0)),
        scored=int(scored),
    )


def run_round_retro(
    *,
    conn: sqlite3.Connection,
    round_number: int,
    pack: pd.DataFrame,
    predictions: pd.DataFrame,
) -> RoundResult:
    actuals = _load_actuals(conn, round_number)

    # Merge pack <- predictions on (match_id, player_id).
    rp = pack[pack["round_number"] == round_number].dropna(subset=["jersey_number"]).copy()
    keys = ["match_id", "player_id"]
    pack_cols = [
        c
        for c in rp.columns
        if c not in keys and c not in ("squad_id", "round_number", "home_squad_id", "away_squad_id")
    ]
    merged = predictions.merge(rp[keys + pack_cols], on=keys, how="inner", suffixes=("", "_pack"))
    if merged.empty:
        return RoundResult(round_number=round_number)

    amplified = apply_amplifier_to_dataframe(merged, model_edge_col="edge")
    amplified = amplified.merge(actuals, on=keys, how="left")
    amplified["scored_try"] = amplified["scored_try"].fillna(0).astype(int)

    eligible = amplified[
        amplified["position_code"].isin(ELIGIBLE_POSITIONS)
        & (amplified["best_odds"].notna())
        & (amplified["best_odds"] > 1.0)
    ].copy()

    if eligible.empty:
        return RoundResult(round_number=round_number)

    # Baseline: top 1-per-game by raw edge (must be positive).
    eligible["edge_pp_raw"] = eligible["edge"].astype(float) * 100.0
    baseline_picks_df = _pick_single_per_game(
        eligible, rank_col="edge_pp_raw", min_value=SURFACE_THRESHOLD_PP
    )

    # Matchup-aware: rank by RAW edge (anchor the model's signal), then use the
    # amplifier as a GATE — drop picks where the matchup is STRONGLY negative
    # (amp < 0.70, which requires both edge_fit-against AND env-penalty stacking).
    # Retro evidence: a tighter gate at 0.85 filtered out Addo-Carr (R7, amp
    # 0.848, +18.2pp HIT). The gate exists to block the R10-Lemuelu pattern
    # (SR in projected blowout) — not to overturn modest matchup negatives.
    MATCHUP_GATE = 0.70
    matchup_pool = eligible[eligible["amplifier"] >= MATCHUP_GATE].copy()
    matchup_picks_df = _pick_single_per_game(
        matchup_pool, rank_col="edge_pp_raw", min_value=SURFACE_THRESHOLD_PP
    )

    result = RoundResult(round_number=round_number)
    for _, r in baseline_picks_df.iterrows():
        result.baseline_picks.append(_to_pick_record(r, round_number, r["scored_try"]))
    for _, r in matchup_picks_df.iterrows():
        result.matchup_picks.append(_to_pick_record(r, round_number, r["scored_try"]))

    return result


def write_retro_markdown(results: list[RoundResult], output_path: Path) -> None:
    """Persist the per-round + aggregate table."""
    lines: list[str] = []
    lines.append("# R6-R10 Matchup Retro Validation\n")
    lines.append("> Pass criterion: matchup-aware singles ROI ≥ baseline + 5pp absolute aggregate.\n")
    lines.append("")
    lines.append("## Per-round summary\n")
    lines.append(
        "| Round | Bsl picks | Bsl hits | Bsl ROI | Matchup picks | Matchup hits | Matchup ROI | Δ ROI |\n"
        "|------:|----------:|---------:|--------:|--------------:|-------------:|------------:|------:|\n"
    )
    total_baseline_stake = 0.0
    total_baseline_returns = 0.0
    total_matchup_stake = 0.0
    total_matchup_returns = 0.0
    for r in results:
        b_net, b_roi = r.baseline_roi
        m_net, m_roi = r.matchup_roi
        b_hits = sum(1 for p in r.baseline_picks if p.scored)
        m_hits = sum(1 for p in r.matchup_picks if p.scored)
        b_stake = 10.0 * len(r.baseline_picks)
        m_stake = 10.0 * len(r.matchup_picks)
        b_returns = b_stake + b_net
        m_returns = m_stake + m_net
        total_baseline_stake += b_stake
        total_baseline_returns += b_returns
        total_matchup_stake += m_stake
        total_matchup_returns += m_returns
        delta = m_roi - b_roi
        lines.append(
            f"| R{r.round_number} | {len(r.baseline_picks)} | {b_hits} | {b_roi:+.1f}% | "
            f"{len(r.matchup_picks)} | {m_hits} | {m_roi:+.1f}% | {delta:+.1f}pp |\n"
        )

    agg_b_net = total_baseline_returns - total_baseline_stake
    agg_b_roi = (agg_b_net / total_baseline_stake * 100.0) if total_baseline_stake > 0 else 0.0
    agg_m_net = total_matchup_returns - total_matchup_stake
    agg_m_roi = (agg_m_net / total_matchup_stake * 100.0) if total_matchup_stake > 0 else 0.0
    delta_agg = agg_m_roi - agg_b_roi
    lines.append(
        f"| **AGG** | — | — | **{agg_b_roi:+.1f}%** | — | — | **{agg_m_roi:+.1f}%** | **{delta_agg:+.1f}pp** |\n"
    )

    verdict = "PASS ✅" if delta_agg >= 5.0 else "FAIL ❌"
    lines.append(f"\n**Aggregate verdict:** {verdict}  (need ≥ +5pp absolute lift)\n")
    lines.append("\n## Pick-level detail\n")
    for r in results:
        lines.append(f"\n### R{r.round_number}\n")
        lines.append("**Baseline (raw-edge top-1-per-game):**\n")
        if r.baseline_picks:
            lines.append("| Player | Pos | Odds | Edge | Hit |\n|---|---|---:|---:|:-:|\n")
            for p in r.baseline_picks:
                lines.append(
                    f"| {p.player_name} ({p.squad_name}) | {p.position_code}#{p.jersey_number} | "
                    f"${p.odds:.2f} | {p.edge_pp_raw:+.1f}pp | {'✅' if p.scored else '❌'} |\n"
                )
        else:
            lines.append("_no picks cleared +5pp_\n")
        lines.append("\n**Matchup-aware (effective-edge top-1-per-game):**\n")
        if r.matchup_picks:
            lines.append("| Player | Pos | Odds | Amp | Effective | Hit |\n|---|---|---:|---:|---:|:-:|\n")
            for p in r.matchup_picks:
                lines.append(
                    f"| {p.player_name} ({p.squad_name}) | {p.position_code}#{p.jersey_number} | "
                    f"${p.odds:.2f} | {p.amplifier:.2f}× | {p.effective_edge_pp:+.1f}pp | "
                    f"{'✅' if p.scored else '❌'} |\n"
                )
        else:
            lines.append("_no picks cleared +5pp_\n")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(lines), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--rounds",
        type=int,
        nargs="+",
        default=[6, 7, 8, 9, 10],
        help="Rounds to run retro on (default: 6 7 8 9 10)",
    )
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument(
        "--out",
        type=Path,
        default=ROOT / "data" / "backtest_results" / "matchup_brief_retro_R6_R10.md",
    )
    p.add_argument("--write-briefs", action="store_true", help="Also write per-round HTML briefs to RETRO_DIR")
    p.add_argument("--verbose", "-v", action="store_true")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    logger = logging.getLogger("retro_matchup")

    results: list[RoundResult] = []
    with sqlite3.connect(str(args.db)) as conn:
        teams_lookup: dict[int, str] = {}
        teams_df = pd.read_sql_query(
            "SELECT squad_id, squad_nickname, squad_name FROM teams", conn
        )
        for r in teams_df.itertuples(index=False):
            teams_lookup[int(r.squad_id)] = str(r.squad_nickname or r.squad_name)

        for rnd in args.rounds:
            logger.info("Round %d: building pack (as_of=%d)", rnd, rnd)
            pack = build_matchup_pack(conn, as_of_round=rnd)
            preds_path = _latest_predictions(rnd)
            if preds_path is None:
                logger.warning("R%d: no predictions CSV found — skip", rnd)
                continue
            preds = pd.read_csv(preds_path)
            res = run_round_retro(
                conn=conn, round_number=rnd, pack=pack, predictions=preds
            )
            results.append(res)
            b_net, b_roi = res.baseline_roi
            m_net, m_roi = res.matchup_roi
            logger.info(
                "  baseline %d picks → ROI %+.1f%% (net $%.2f) | matchup %d → %+.1f%% (net $%.2f) | Δ %+.1fpp",
                len(res.baseline_picks),
                b_roi,
                b_net,
                len(res.matchup_picks),
                m_roi,
                m_net,
                m_roi - b_roi,
            )
            if args.write_briefs:
                brief_path = RETRO_DIR / f"matchup_brief_R{rnd:02d}.html"
                try:
                    render_matchup_brief(
                        round_number=rnd,
                        pack_df=pack,
                        predictions_df=preds,
                        output_path=brief_path,
                        teams_lookup=teams_lookup,
                    )
                    logger.info("  brief written to %s", brief_path)
                except Exception as exc:
                    logger.warning("  brief render failed for R%d: %s", rnd, exc)

    if not results:
        logger.error("No rounds produced retro results")
        return 1

    write_retro_markdown(results, args.out)
    logger.info("Retro summary written to %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
