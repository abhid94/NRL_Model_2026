"""Round-wide slate card: 4 multis (one player per match) + per-game scoring rankings.

The 4 slates mirror the classic structure, rebuilt on the validated CalibratedGBM +
naive-edge model (one leg per match across the whole round):
  * CHALK         — highest model P(try) among backs (WG/FB/CE). Safest scorers.
  * VALUE         — highest naive edge in the $2.40-5.00 band.
  * MATCHUP_MAX   — highest naive edge regardless of position/odds.
  * SPINE_VARIANCE— highest naive edge among FE/HB/SR/LK at odds >= $3.00.
Each slate: combined odds, model P(all hit), and partial-hit P(>=k legs) via a
Poisson-binomial. Slates are SPECULATIVE (combos multiply margin + unproven-edge risk)
— small stakes, loud caveat. The per-game section ranks EVERY priced player by model
P(try) high->low, tonight's game first.

Usage:
    python3 scripts/generate_slate_card_2026.py --round 16 \
        --html data/backtest_results/round_card_R16.html
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import DB_PATH
from src.db import get_connection
from scripts.generate_round_card_2026 import score_round

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("slate_card")

BACKS = frozenset({"WG", "FB", "CE"})
SPINE = frozenset({"FE", "HB", "SR", "LK"})


def poisson_binomial_ge(probs: list[float]) -> dict[int, float]:
    """P(>= k successes) for independent Bernoulli trials with given probs."""
    pmf = np.array([1.0])
    for p in probs:
        pmf = np.convolve(pmf, [1 - p, p])  # add one trial
    # pmf[k] = P(exactly k). Build P(>=k).
    ge = {k: float(pmf[k:].sum()) for k in range(len(probs) + 1)}
    return ge


def _pick(group: pd.DataFrame, rule: str) -> pd.Series | None:
    """Select one leg from a single match's priced players per the slate rule."""
    g = group
    if rule == "CHALK":
        cand = g[g["position_code"].isin(BACKS)]
        return cand.nlargest(1, "model_prob").iloc[0] if not cand.empty else None
    if rule == "VALUE":
        cand = g[g["best_odds"].between(2.40, 5.00)]
        return cand.nlargest(1, "naive_edge").iloc[0] if not cand.empty else None
    if rule == "MATCHUP_MAX":
        return g.nlargest(1, "naive_edge").iloc[0] if not g.empty else None
    if rule == "SPINE_VARIANCE":
        cand = g[g["position_code"].isin(SPINE) & (g["best_odds"] >= 3.00)]
        return cand.nlargest(1, "naive_edge").iloc[0] if not cand.empty else None
    return None


SLATE_DEFS = [
    ("CHALK", "Safest scorers — highest model probability back per game.", 20.0),
    ("VALUE", "Best naive edge per game in the $2.40-5.00 band.", 15.0),
    ("MATCHUP_MAX", "Highest naive edge per game, any position/odds.", 10.0),
    ("SPINE_VARIANCE", "Best-edge spine/back-row ($3.00+) per game — high variance.", 10.0),
]


def build_slates(board: pd.DataFrame, settled: bool) -> list[dict]:
    games = sorted(board["matchup"].unique(),
                   key=lambda mu: board[board["matchup"] == mu]["utc_start_time"].iloc[0])
    slates = []
    for name, blurb, stake in SLATE_DEFS:
        legs = []
        for mu in games:
            leg = _pick(board[board["matchup"] == mu], name)
            if leg is not None:
                legs.append(leg)
        if not legs:
            continue
        probs = [float(l["model_prob"]) for l in legs]
        combined_odds = float(np.prod([float(l["best_odds"]) for l in legs]))
        p_all = float(np.prod(probs))
        ge = poisson_binomial_ge(probs)
        n = len(legs)
        leg_rows = []
        for l in legs:
            row = {"player": l["player"], "matchup": l["matchup"],
                   "position": l["position_code"], "odds": float(l["best_odds"]),
                   "book": l["book"], "model_prob": float(l["model_prob"]),
                   "edge": float(l["naive_edge"])}
            if settled and "won" in board.columns and pd.notna(l.get("won")):
                row["won"] = int(l["won"])
            slates_leg_won = row.get("won")
            leg_rows.append(row)
        slate = {"name": name, "blurb": blurb, "stake": stake, "n": n,
                 "legs": leg_rows, "combined_odds": combined_odds, "p_all": p_all,
                 "ge": {k: ge[k] for k in range(max(1, n - 3), n + 1)}}
        if settled and "won" in board.columns:
            hits = sum(1 for l in leg_rows if l.get("won") == 1)
            slate["hits"] = hits
            slate["full_won"] = (hits == n)
        slates.append(slate)
    return slates


def per_game_rankings(board: pd.DataFrame) -> list[dict]:
    games = sorted(board["matchup"].unique(),
                   key=lambda mu: board[board["matchup"] == mu]["utc_start_time"].iloc[0])
    out = []
    for mu in games:
        g = board[board["matchup"] == mu].sort_values("model_prob", ascending=False)
        out.append({"matchup": mu, "kickoff": g["utc_start_time"].iloc[0], "rows": g})
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Round-wide slate card + per-game rankings")
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--bankroll", type=float, default=10_000.0)
    p.add_argument("--provisional", action="store_true")
    p.add_argument("--html", type=str, default=None)
    args = p.parse_args()

    conn = get_connection(DB_PATH)
    try:
        board, settled = score_round(conn, args.round)
    finally:
        conn.close()
    if board.empty:
        LOGGER.error("No scored board for R%d (need features + odds)", args.round)
        return

    slates = build_slates(board, settled)
    games = per_game_rankings(board)

    # Recommended value picks (backs/spine, $2.50-4.50, edge>=5pp) + stakes, for BET badges
    from scripts.generate_round_card_2026 import core_singles
    core = core_singles(board, args.bankroll, 33.0)
    recommended = {(int(r["match_id"]), int(r["player_id"])): float(r["stake"])
                   for _, r in core.iterrows()} if not core.empty else {}

    print(f"\nRound {args.round}: {len(games)} games, {len(slates)} slates, "
          f"{len(board)} priced players")
    for s in slates:
        print(f"  {s['name']:<14s} {s['n']} legs @ ${s['combined_odds']:.0f}  "
              f"P(all)={s['p_all']*100:.1f}%  legs=" +
              ", ".join(l["player"] for l in s["legs"]))

    if args.html:
        from src.reporting.restricted_card_html import render_round_slate_html
        html_str = render_round_slate_html(slates, games, args.round, args.bankroll,
                                           settled, provisional=args.provisional,
                                           recommended=recommended)
        Path(args.html).parent.mkdir(parents=True, exist_ok=True)
        Path(args.html).write_text(html_str, encoding="utf-8")
        print(f"\nSaved slate card HTML to {args.html}")


if __name__ == "__main__":
    main()
