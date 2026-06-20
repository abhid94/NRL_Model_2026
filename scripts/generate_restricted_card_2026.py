"""Generate the restricted singles betting card for a 2026 round.

Implements the configuration validated by the real-odds backtest harness
(scripts/run_real_odds_backtest_2026.py --grid):

    model      = CalibratedGBM (well-calibrated; the production ensemble is
                 overconfident on 2026 and -EV on the realistic card)
    edge       = NAIVE  (model_prob - 1/best_odds) — must beat the posted price,
                 NOT the self-referential devig
    positions  = backs + spine (FB/WG/CE/FE/HB) — the calibrated region
    odds band  = $2.50 - $4.50 — avoids the overconfident longshot trap
    staking    = flat or quarter-Kelly with CLAUDE.md caps; SINGLES ONLY
                 (combos held until the model is recalibrated)

Backtested R5-R14 on real best-of-8 prices: +27.6% ROI (flat), 63 bets, 38% hit.

Works for any round that has bookmaker odds loaded:
  * settled round  -> shows the card AND the realized result (won/lost)
  * upcoming round -> shows the card to place (needs odds + team lists pulled first)

Usage:
    python3 scripts/generate_restricted_card_2026.py --round 14
    python3 scripts/generate_restricted_card_2026.py --round 15 --stake-mode flat --flat-stake 100
    python3 scripts/generate_restricted_card_2026.py --round 15 --bankroll 12000 --stake-mode kelly
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import DB_PATH, FEATURE_STORE_DIR
from src.db import get_connection
from src.evaluation.backtest import BacktestConfig, apply_staking
from src.features.feature_store import build_feature_store
from src.models.baseline import BetRecommendation
from src.odds.bookmaker import get_round_bookmaker_odds

# Reuse the validated harness pieces (model factory, restricted position set, train loader)
from scripts.run_real_odds_backtest_2026 import BACKS_SPINE, load_train_stores, make_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("restricted_card")

SEASON = 2026


def _is_settled(conn, season: int, round_number: int) -> bool:
    row = conn.execute(
        f"""SELECT COUNT(*) FROM player_stats_{season} ps
            JOIN matches_{season} m ON ps.match_id = m.match_id
            WHERE m.round_number = ?""",
        (round_number,),
    ).fetchone()
    return bool(row and row[0] > 0)


def _round_features(conn, season: int, round_number: int) -> tuple[pd.DataFrame, bool]:
    """Return (this round's feature rows, settled?)."""
    settled = _is_settled(conn, season, round_number)
    if settled:
        cached = FEATURE_STORE_DIR / f"feature_store_{season}_full.parquet"
        store = pd.read_parquet(cached) if cached.exists() else \
            build_feature_store(conn, season, as_of_round=None, include_target=True)
        pred = store[store["round_number"] == round_number].copy()
    else:
        pred = build_feature_store(conn, season, as_of_round=round_number, include_target=False)
        pred = pred[pred["round_number"] == round_number].copy()
    return pred, settled


def _display_context(conn, season: int, round_number: int) -> pd.DataFrame:
    """Player names + match context (home/away, venue, kickoff) for the card."""
    matches = pd.read_sql_query(
        f"""SELECT m.match_id, m.utc_start_time, m.venue_name,
                   hs.squad_nickname AS home, aws.squad_nickname AS away
            FROM matches_{season} m
            JOIN teams hs ON m.home_squad_id = hs.squad_id
            JOIN teams aws ON m.away_squad_id = aws.squad_id
            WHERE m.round_number = ?""",
        conn, params=(round_number,),
    )
    players = pd.read_sql_query(
        f"SELECT DISTINCT player_id, display_name FROM players_{season}", conn,
    )
    return matches, players


def generate_card(
    conn, round_number: int, bankroll: float, stake_mode: str, flat_stake: float,
    min_edge: float, min_odds: float, max_odds: float, positions: frozenset[str],
) -> pd.DataFrame:
    pred, settled = _round_features(conn, SEASON, round_number)
    if pred.empty:
        LOGGER.error("No features for %d Round %d", SEASON, round_number)
        return pd.DataFrame()

    # Train CalibratedGBM on all prior data (2024 + 2025 + 2026 rounds < N)
    train_stores = load_train_stores()
    cached_full = FEATURE_STORE_DIR / f"feature_store_{SEASON}_full.parquet"
    if cached_full.exists():
        full26 = pd.read_parquet(cached_full)
        train_stores.append(full26[full26["round_number"] < round_number])
    train_df = pd.concat(train_stores, ignore_index=True)
    train_df = train_df[train_df["scored_try"].notna()]

    model = make_model(fast=True)
    model.fit(train_df, train_df["scored_try"].values)
    pred["model_prob"] = model.predict_proba(pred)

    # Real best-of-8 odds
    odds = get_round_bookmaker_odds(conn, round_number, SEASON)
    if odds.empty:
        LOGGER.error("No bookmaker odds for Round %d — pull odds first (weekly pipeline step 0.5)",
                     round_number)
        return pd.DataFrame()
    df = pred.merge(
        odds[["match_id", "player_id", "best_odds", "best_bookmaker", "best_bookmaker_display"]],
        on=["match_id", "player_id"], how="inner",
    )

    # Restricted-card filters + NAIVE edge
    df = df[
        df["best_odds"].notna() & (df["best_odds"] >= min_odds) & (df["best_odds"] <= max_odds)
        & df["position_code"].isin(positions) & df["model_prob"].notna()
    ].copy()
    df["naive_implied"] = 1.0 / df["best_odds"]
    df["naive_edge"] = df["model_prob"] - df["naive_implied"]
    df = df[df["naive_edge"] >= min_edge]
    if df.empty:
        LOGGER.warning("No qualifying picks for Round %d under the restricted card", round_number)
        return pd.DataFrame()

    # Stake via the production constraint pipeline (per-bet 5%, per-match 4, round 20%)
    config = BacktestConfig(
        initial_bankroll=bankroll,
        flat_stake=(flat_stake if stake_mode == "flat" else None),
    )
    bets = [
        BetRecommendation(
            match_id=int(r["match_id"]), player_id=int(r["player_id"]),
            model_prob=float(r["model_prob"]), implied_prob=float(r["naive_implied"]),
            odds=float(r["best_odds"]), edge=float(r["naive_edge"]),
            position_code=str(r["position_code"]),
        )
        for _, r in df.iterrows()
    ]
    bets = apply_staking(bets, bankroll, config)
    staked = {(b.match_id, b.player_id): b.stake for b in bets}
    df = df[df.apply(lambda r: (int(r["match_id"]), int(r["player_id"])) in staked, axis=1)].copy()
    df["stake"] = df.apply(lambda r: staked[(int(r["match_id"]), int(r["player_id"]))], axis=1)

    # Display context
    matches, players = _display_context(conn, SEASON, round_number)
    df = df.merge(players, on="player_id", how="left").merge(matches, on="match_id", how="left")
    df["matchup"] = df["home"] + " v " + df["away"]

    cols = ["utc_start_time", "matchup", "display_name", "position_code", "best_odds",
            "best_bookmaker_display", "model_prob", "naive_implied", "naive_edge", "stake"]
    if settled and "scored_try" in df.columns:
        df["won"] = df["scored_try"].astype("Int64")
        cols.append("won")
    out = df[cols].sort_values(["utc_start_time", "naive_edge"], ascending=[True, False])
    out = out.rename(columns={"display_name": "player", "best_bookmaker_display": "book",
                              "model_prob": "model_p"})
    return out.reset_index(drop=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Restricted ATS singles card for a 2026 round")
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--bankroll", type=float, default=10_000.0)
    p.add_argument("--stake-mode", choices=["flat", "kelly"], default="flat")
    p.add_argument("--flat-stake", type=float, default=33.0,
                   help="Flat stake per single (default 33 = ~1/3 of a normal unit, "
                        "reduced because the edge is not yet statistically proven)")
    p.add_argument("--min-edge", type=float, default=0.05)
    p.add_argument("--min-odds", type=float, default=2.5)
    p.add_argument("--max-odds", type=float, default=4.5)
    p.add_argument("--backs-only", action="store_true",
                   help="Restrict to FB/WG/CE only (vs backs+spine)")
    p.add_argument("--output", type=str, default=None, help="CSV output path")
    p.add_argument("--html", type=str, default=None, help="HTML deliverable output path")
    p.add_argument("--provisional", action="store_true",
                   help="Flag lineups as provisional (last-known, not official team lists)")
    args = p.parse_args()

    positions = frozenset({"FB", "WG", "CE"}) if args.backs_only else BACKS_SPINE
    conn = get_connection(DB_PATH)
    try:
        card = generate_card(
            conn, args.round, args.bankroll, args.stake_mode, args.flat_stake,
            args.min_edge, args.min_odds, args.max_odds, positions,
        )
    finally:
        conn.close()

    if card.empty:
        return

    pd.set_option("display.max_rows", None, "display.width", 200)
    print("\n" + "=" * 100)
    print(f"RESTRICTED SINGLES CARD — 2026 Round {args.round}  "
          f"(CalGBM | naive edge | {'/'.join(sorted(positions))} | "
          f"${args.min_odds:.2f}-${args.max_odds:.2f} | {args.stake_mode})")
    print("=" * 100)
    show = card.copy()
    for c in ("model_p", "naive_implied", "naive_edge"):
        show[c] = (show[c] * 100).round(1)
    show["stake"] = show["stake"].round(0)
    show["best_odds"] = show["best_odds"].round(2)
    print(show.to_string(index=False))

    total = card["stake"].sum()
    print(f"\n  Picks: {len(card)}   Total stake: ${total:,.0f}   "
          f"Exposure: {100*total/args.bankroll:.1f}% of ${args.bankroll:,.0f}")
    if "won" in card.columns and card["won"].notna().any():
        payout = (card["stake"] * card["best_odds"] * card["won"]).sum()
        print(f"  [SETTLED] Wins: {int(card['won'].sum())}/{len(card)}   "
              f"Payout: ${payout:,.0f}   Profit: ${payout-total:,.0f}   "
              f"ROI: {100*(payout-total)/total:+.1f}%")

    if args.output:
        card.to_csv(args.output, index=False)
        print(f"\n  Saved card to {args.output}")

    if args.html:
        from src.reporting.restricted_card_html import render_card_html
        settled = "won" in card.columns
        config_label = (
            f"CalibratedGBM · naive edge · {'/'.join(sorted(positions))} · "
            f"${args.min_odds:.2f}-${args.max_odds:.2f} · flat ${args.flat_stake:.0f} (reduced)"
        )
        html_str = render_card_html(card, args.round, args.bankroll, settled, config_label,
                                    provisional=args.provisional)
        Path(args.html).parent.mkdir(parents=True, exist_ok=True)
        Path(args.html).write_text(html_str, encoding="utf-8")
        print(f"  Saved HTML deliverable to {args.html}")


if __name__ == "__main__":
    main()
