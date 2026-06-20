"""Comprehensive round card: core singles + full board + round-wide multis.

Extends the restricted singles card (scripts/generate_restricted_card_2026.py) with
everything the user wants to see in one HTML:

  1. CORE SINGLES  — the validated +EV play (backs/spine, $2.50-4.50, naive edge,
     reduced flat stake). This is what to actually bet.
  2. FULL BOARD    — every eligible-position pick with a positive naive edge across
     all games, informational, for the manual overlay.
  3. ROUND-WIDE MULTIS — suggested cross-game doubles/trebles/4-folds built from the
     board. SPECULATIVE: combos multiply the bookmaker margin and the unproven-edge
     risk, so they carry tiny stakes and a loud warning. Cross-game legs only
     (same-game ATS outcomes are correlated).

Reuses the scoring engine, model, and odds from the restricted generator (one model
fit). Honest framing is preserved throughout.

Usage:
    python3 scripts/generate_round_card_2026.py --round 15 --bankroll 10000 \
        --provisional --html data/backtest_results/round_card_R15.html
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.config import DB_PATH, ELIGIBLE_POSITION_CODES, FEATURE_STORE_DIR
from src.db import get_connection
from src.evaluation.backtest import BacktestConfig, apply_staking
from src.models.baseline import BetRecommendation
from src.odds.bookmaker import get_round_bookmaker_odds

from scripts.generate_restricted_card_2026 import SEASON, _display_context, _round_features
from scripts.run_real_odds_backtest_2026 import BACKS_SPINE, load_train_stores, make_model

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger("round_card")

CORE_MIN_ODDS, CORE_MAX_ODDS, CORE_MIN_EDGE = 2.5, 4.5, 0.05
BOARD_MIN_ODDS, BOARD_MIN_EDGE = 2.0, 0.03


def score_round(conn, round_number: int) -> tuple[pd.DataFrame, bool]:
    """Score every priced player: model_prob + naive edge + display context."""
    pred, settled = _round_features(conn, SEASON, round_number)
    if pred.empty:
        return pd.DataFrame(), settled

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

    odds = get_round_bookmaker_odds(conn, round_number, SEASON)
    if odds.empty:
        return pd.DataFrame(), settled
    df = pred.merge(
        odds[["match_id", "player_id", "best_odds", "best_bookmaker_display"]],
        on=["match_id", "player_id"], how="inner",
    )
    df = df[df["best_odds"].notna() & (df["best_odds"] > 1.0) & df["model_prob"].notna()].copy()
    df["naive_implied"] = 1.0 / df["best_odds"]
    df["naive_edge"] = df["model_prob"] - df["naive_implied"]

    # --- Matchday-17 correction (prediction rounds only) ---------------------
    # The feature store carries forward each player's TYPICAL jersey for
    # prediction rounds, which mislabels reserves as starters (e.g. a reserve
    # named at jersey 22 gets the store's typical jersey 5). For the upcoming
    # round, take the authoritative jersey from THIS round's team list, drop
    # extended-squad reserves (jersey > 17), and re-derive the named position
    # from that jersey so the card shows only the real matchday 17.
    if not settled:
        from src.config import position_from_jersey
        from src.features.player_features import _position_group_from_code
        tl = pd.read_sql_query(
            f"SELECT match_id, player_id, jersey_number AS tl_jersey "
            f"FROM team_lists_{SEASON} WHERE round_number = ?",
            conn, params=(round_number,),
        )
        df = df.merge(tl, on=["match_id", "player_id"], how="left")
        df = df[df["tl_jersey"].notna() & (df["tl_jersey"] <= 17)].copy()
        df["jumper_number"] = df["tl_jersey"].astype(int)
        _pos = df["tl_jersey"].apply(lambda j: position_from_jersey(int(j)))
        df["position_code"] = _pos.apply(lambda p: p.code)
        df["position_group"] = df["position_code"].apply(_position_group_from_code)

    matches, players = _display_context(conn, SEASON, round_number)
    df = df.merge(players, on="player_id", how="left").merge(matches, on="match_id", how="left")
    df["matchup"] = df["home"] + " v " + df["away"]
    if settled and "scored_try" in df.columns:
        df["won"] = df["scored_try"].astype("Int64")
    df = df.rename(columns={"display_name": "player", "best_bookmaker_display": "book"})
    return df, settled


def core_singles(board: pd.DataFrame, bankroll: float, flat_stake: float) -> pd.DataFrame:
    df = board[
        board["position_code"].isin(BACKS_SPINE)
        & board["best_odds"].between(CORE_MIN_ODDS, CORE_MAX_ODDS)
        & (board["naive_edge"] >= CORE_MIN_EDGE)
    ].copy()
    if df.empty:
        return df
    config = BacktestConfig(initial_bankroll=bankroll, flat_stake=flat_stake)
    bets = [BetRecommendation(int(r["match_id"]), int(r["player_id"]), float(r["model_prob"]),
                              float(r["naive_implied"]), float(r["best_odds"]),
                              float(r["naive_edge"]), position_code=str(r["position_code"]))
            for _, r in df.iterrows()]
    bets = apply_staking(bets, bankroll, config)
    staked = {(b.match_id, b.player_id): b.stake for b in bets}
    df = df[df.apply(lambda r: (int(r["match_id"]), int(r["player_id"])) in staked, axis=1)].copy()
    df["stake"] = df.apply(lambda r: staked[(int(r["match_id"]), int(r["player_id"]))], axis=1)
    return df.sort_values(["utc_start_time", "naive_edge"], ascending=[True, False])


def full_board(board: pd.DataFrame) -> pd.DataFrame:
    df = board[
        board["position_code"].isin(ELIGIBLE_POSITION_CODES)
        & (board["best_odds"] >= BOARD_MIN_ODDS)
        & (board["naive_edge"] >= BOARD_MIN_EDGE)
    ].copy()
    return df.sort_values(["utc_start_time", "naive_edge"], ascending=[True, False])


def build_multis(board: pd.DataFrame) -> list[dict]:
    """Cross-game doubles/trebles/4-folds from the best leg per game.

    Combined probability = product of leg model_prob (cross-game ATS ≈ independent).
    Combined naive edge = combined_prob - 1/combined_odds. These are shown honestly:
    even when singles are +EV, compounding 3-4 books' margins often makes a multi -EV.
    """
    cand = board[
        board["position_code"].isin(ELIGIBLE_POSITION_CODES)
        & board["best_odds"].between(2.0, 5.0)
        & (board["naive_edge"] >= CORE_MIN_EDGE)
    ].copy()
    if cand.empty:
        return []
    best_per_game = (cand.sort_values("naive_edge", ascending=False)
                         .drop_duplicates("matchup", keep="first"))
    settled = "won" in board.columns

    def make(name, legs, stake, blurb):
        combo_odds = float(legs["best_odds"].product())
        combo_prob = float(legs["model_prob"].product())
        combo_edge = combo_prob - 1.0 / combo_odds
        m = {
            "name": name, "blurb": blurb,
            "legs": [{"player": r["player"], "matchup": r["matchup"],
                      "odds": float(r["best_odds"]), "model_p": float(r["model_prob"]),
                      "won": (int(r["won"]) if settled and pd.notna(r.get("won")) else None)}
                     for _, r in legs.iterrows()],
            "combo_odds": combo_odds, "combo_prob": combo_prob,
            "combo_edge": combo_edge, "stake": stake,
        }
        if settled:
            all_won = all(l["won"] == 1 for l in m["legs"])
            m["won"] = all_won
            m["payout"] = stake * combo_odds if all_won else 0.0
        return m

    multis = []
    if len(best_per_game) >= 2:
        legs = best_per_game.nlargest(2, "model_prob")  # shortest-priced, highest prob
        multis.append(make("Banker Double", legs, 20.0,
                           "2 highest-probability legs across different games."))
    if len(best_per_game) >= 3:
        legs = best_per_game.nlargest(3, "naive_edge")
        multis.append(make("Value Treble", legs, 15.0,
                           "3 highest-edge legs across different games."))
    if len(best_per_game) >= 4:
        legs = best_per_game.nlargest(4, "naive_edge")
        multis.append(make("Value 4-Fold", legs, 10.0,
                           "4 highest-edge legs — lottery ticket, high variance."))
    return multis


def main() -> None:
    p = argparse.ArgumentParser(description="Comprehensive round card (singles + board + multis)")
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--bankroll", type=float, default=10_000.0)
    p.add_argument("--flat-stake", type=float, default=33.0)
    p.add_argument("--provisional", action="store_true")
    p.add_argument("--html", type=str, default=None)
    args = p.parse_args()

    conn = get_connection(DB_PATH)
    try:
        board, settled = score_round(conn, args.round)
        if board.empty:
            LOGGER.error("No scored board for Round %d (need features + odds)", args.round)
            return
        core = core_singles(board, args.bankroll, args.flat_stake)
        full = full_board(board)
        multis = build_multis(full)
    finally:
        conn.close()

    # Console summary
    print(f"\nRound {args.round}: core singles={len(core)}, full board={len(full)}, "
          f"multis={len(multis)}")
    if not core.empty:
        print(core[["matchup", "player", "position_code", "best_odds", "book",
                    "model_prob", "naive_edge", "stake"]].to_string(index=False))

    if args.html:
        from src.reporting.restricted_card_html import render_comprehensive_html
        html_str = render_comprehensive_html(
            core, full, multis, args.round, args.bankroll, settled, provisional=args.provisional)
        Path(args.html).parent.mkdir(parents=True, exist_ok=True)
        Path(args.html).write_text(html_str, encoding="utf-8")
        print(f"\nSaved comprehensive HTML to {args.html}")


if __name__ == "__main__":
    main()
