"""Real-odds walk-forward backtest for 2026 ATS — the decision harness.

Answers the #1 question for live betting: **does the model's edge survive REAL
Australian bookmaker prices (15-20% ATS overround), and how much of it is just
line-shopping best-of-8 vs a single book?**

Unlike ``src/evaluation/backtest.py`` (which resolves bets against the
Betfair-devigged ``betfair_implied_prob`` — a low-margin benchmark that does NOT
exist for 2026), this harness resolves EVERY bet against the actual decimal odds
we would receive from ``bookmaker_odds_2026``, with wins taken from
``player_stats_2026.tries``.

It reports, side by side:
  * NAIVE edge    = model_prob - 1/price        (honest: must beat the price we pay)
  * DEVIGGED edge = model_prob - devig(price)    (current production logic)
  * best-of-8 line-shopped price vs each single bookmaker
  * per-round P&L, hit rate, average odds/edge, max drawdown
  * edge-as-CLV proxy vs the 8-book devigged consensus (NOT true line-movement CLV
    — all 2026 odds are a single pre-kick snapshot, so real CLV is uncomputable today)

DECISION RULE: if NAIVE-edge ROI on best-of-8 is negative and only the DEVIGGED
number is positive, the "edge" is a devig artifact — do not scale stakes.

Usage:
    python3 scripts/run_real_odds_backtest_2026.py             # rebuild 2026 store, production model
    python3 scripts/run_real_odds_backtest_2026.py --no-rebuild
    python3 scripts/run_real_odds_backtest_2026.py --fast      # CalibratedGBM (10x faster) for iteration
    python3 scripts/run_real_odds_backtest_2026.py --min-round 5
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import (
    BOOKMAKER_MARGIN_CORRECTION,
    DB_PATH,
    ELIGIBLE_POSITION_CODES,
    FEATURE_STORE_DIR,
    MIN_EDGE_THRESHOLD,
)
from src.db import get_connection
from src.evaluation.backtest import BacktestConfig, apply_staking
from src.features.feature_store import build_feature_store, save_feature_store
from src.models.baseline import BetRecommendation
from src.odds.bookmaker import (
    compute_bookmaker_margins,
    get_bookmaker_correction,
    get_round_bookmaker_odds,
)
from src.odds.devig import devig_bookmaker_ats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger("real_odds_backtest")

TRAIN_SEASONS = [2024, 2025]
TARGET_SEASON = 2026


# ---------------------------------------------------------------------------
# Feature stores
# ---------------------------------------------------------------------------

def load_train_stores() -> list[pd.DataFrame]:
    """Load cached 2024 + 2025 feature stores (full-season, leakage-safe)."""
    stores = []
    for year in TRAIN_SEASONS:
        path = FEATURE_STORE_DIR / f"feature_store_{year}.parquet"
        if not path.exists():
            LOGGER.error("Missing %s — build it with scripts/run_roi_backtest.py", path)
            sys.exit(1)
        df = pd.read_parquet(path)
        LOGGER.info("Loaded %d: %d rows x %d cols", year, len(df), len(df.columns))
        stores.append(df)
    return stores


def build_target_store(conn, rebuild: bool) -> pd.DataFrame:
    """Build (or load) the FULL 2026 season feature store.

    The cached ``feature_store_2026.parquet`` is only a single prediction round,
    so for a walk-forward backtest we must build the whole settled season. The
    build is leakage-safe (every rolling feature is ``.shift(1)``-guarded), so a
    single full-season build is correct — walk-forward only controls the training
    set, not the features.
    """
    path = FEATURE_STORE_DIR / f"feature_store_{TARGET_SEASON}_full.parquet"
    if not rebuild and path.exists():
        df = pd.read_parquet(path)
        LOGGER.info("Loaded cached full %d store: %d rows", TARGET_SEASON, len(df))
        return df
    LOGGER.info("Building full %d feature store (all settled rounds)...", TARGET_SEASON)
    df = build_feature_store(conn, TARGET_SEASON, as_of_round=None, include_target=True)
    save_feature_store(df, str(path))
    LOGGER.info("Built full %d store: %d rows x %d cols, rounds %s",
                TARGET_SEASON, len(df), len(df.columns), sorted(df["round_number"].unique()))
    return df


def make_model(fast: bool):
    """Return the production model, or a faster CalibratedGBM for iteration."""
    if fast:
        from src.models.calibration import CalibratedModel
        from src.models.gbm import GBMModel
        return CalibratedModel(
            GBMModel(n_estimators=150, max_depth=4, reg_alpha=3.0,
                     reg_lambda=3.0, min_child_samples=80),
            method="sigmoid", cal_rounds=5,
        )
    from src.pipeline.weekly_pipeline import get_default_model
    return get_default_model()


# ---------------------------------------------------------------------------
# Walk-forward prediction (fit ONCE per round, then evaluate many price configs)
# ---------------------------------------------------------------------------

def predict_rounds(
    train_stores: list[pd.DataFrame],
    target_store: pd.DataFrame,
    conn,
    fast: bool,
    min_round: int,
    corrections: dict[str, float],
) -> tuple[dict[int, pd.DataFrame], list[str]]:
    """Walk-forward: for each settled 2026 round, fit on prior data, predict, and
    merge real bookmaker odds. Returns ``{round: merged_df}``.

    The model is fit ONCE per round (model_prob is price-independent), so the many
    price/edge configurations downstream are evaluated cheaply against cached
    predictions — and crucially, model_prob is computed before any price logic, so
    no price choice can contaminate the prediction.
    """
    prior = pd.concat(train_stores, ignore_index=True)

    rounds_with_target = sorted(
        r for r in target_store["round_number"].unique() if r >= min_round
    )
    round_data: dict[int, pd.DataFrame] = {}
    all_book_keys: set[str] = set()

    for rnd in rounds_with_target:
        pred_df = target_store[target_store["round_number"] == rnd].copy()
        if pred_df.empty:
            continue

        odds_df = get_round_bookmaker_odds(conn, int(rnd), TARGET_SEASON)
        if odds_df.empty:
            LOGGER.info("Round %d: no bookmaker odds — skipping", rnd)
            continue

        # Training data: all prior seasons + this season's earlier rounds
        train_df = pd.concat(
            [prior, target_store[target_store["round_number"] < rnd]],
            ignore_index=True,
        )
        if train_df.empty:
            continue

        model = make_model(fast)
        try:
            model.fit(train_df, train_df["scored_try"].values)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Round %d: model fit failed: %s", rnd, exc)
            continue

        pred_df["model_prob"] = model.predict_proba(pred_df)

        # Merge real odds (best-of-8 + per-book columns)
        merged = pred_df.merge(
            odds_df, on=["match_id", "player_id"], how="inner", suffixes=("", "_odds")
        )
        if merged.empty:
            LOGGER.info("Round %d: no players matched odds — skipping", rnd)
            continue

        # 8-book devigged consensus (for CLV proxy): median over books of devigged implied.
        # Per-book columns come from odds_df (the pivot), NOT the merged frame — the
        # feature store has its own non-numeric "odds_band" column we must not treat as a book.
        book_cols = [c for c in odds_df.columns if c.startswith("odds_")]
        merged["consensus_devig_prob"] = _consensus_devig(merged, book_cols, corrections)
        all_book_keys.update(c.replace("odds_", "") for c in book_cols)

        round_data[int(rnd)] = merged
        LOGGER.info("Round %d: %d eligible-priced players, %d books",
                    rnd, len(merged), len(book_cols))

    return round_data, sorted(all_book_keys)


def _consensus_devig(df: pd.DataFrame, book_cols: list[str],
                     corrections: dict[str, float]) -> np.ndarray:
    """Median across books of each book's devigged implied probability."""
    out = np.full(len(df), np.nan)
    for i, (_, row) in enumerate(df.iterrows()):
        devigs = []
        for col in book_cols:
            odds = pd.to_numeric(row[col], errors="coerce")
            if pd.notna(odds) and odds > 1.0:
                book = col.replace("odds_", "")
                corr = corrections.get(book, BOOKMAKER_MARGIN_CORRECTION)
                devigs.append(devig_bookmaker_ats(float(odds), bookmaker_correction=corr))
        if devigs:
            out[i] = float(np.median(devigs))
    return out


# ---------------------------------------------------------------------------
# Simulation against real prices
# ---------------------------------------------------------------------------

def _implied(price: float, book: str, mode: str, corrections: dict[str, float]) -> float:
    """Implied probability used for the edge, by mode."""
    if mode == "naive":
        return 1.0 / price
    corr = corrections.get(book, BOOKMAKER_MARGIN_CORRECTION)
    return devig_bookmaker_ats(price, bookmaker_correction=corr)


def simulate(
    round_data: dict[int, pd.DataFrame],
    edge_mode: str,      # "naive" | "devig"
    price_mode: str,     # "best" | a bookmaker key (single-book)
    config: BacktestConfig,
    corrections: dict[str, float],
    min_edge: float,
    min_odds: float | None = None,
    max_odds: float | None = None,
    positions: frozenset[str] | None = None,
) -> dict:
    """Walk the bankroll across rounds for one (edge_mode, price_mode) config.

    Resolves every bet against the real price (``best_odds`` or a single book's
    ``odds_<book>``) and the realized ``scored_try``. Reuses ``apply_staking`` so
    the staking constraints exactly match production.
    """
    bankroll = config.initial_bankroll
    per_round, per_bet = [], []

    for rnd in sorted(round_data):
        rd = round_data[rnd]

        if price_mode == "best":
            price = rd["best_odds"]
            book = rd["best_bookmaker"].astype(str)
        else:
            col = f"odds_{price_mode}"
            if col not in rd.columns:
                continue
            price = rd[col]
            book = pd.Series([price_mode] * len(rd), index=rd.index)

        pos_set = positions if positions is not None else ELIGIBLE_POSITION_CODES
        df = rd.copy()
        df["_price"] = pd.to_numeric(price, errors="coerce")
        df["_book"] = book.values
        df = df[
            df["_price"].notna()
            & (df["_price"] > 1.0)
            & df["model_prob"].notna()
            & df["position_code"].isin(pos_set)
        ]
        if min_odds is not None:
            df = df[df["_price"] >= min_odds]
        if max_odds is not None:
            df = df[df["_price"] <= max_odds]
        if df.empty:
            continue

        df["_implied"] = [
            _implied(float(p), str(b), edge_mode, corrections)
            for p, b in zip(df["_price"], df["_book"])
        ]
        df["_edge"] = df["model_prob"] - df["_implied"]

        bets = [
            BetRecommendation(
                match_id=int(r["match_id"]),
                player_id=int(r["player_id"]),
                model_prob=float(r["model_prob"]),
                implied_prob=float(r["_implied"]),
                odds=float(r["_price"]),
                edge=float(r["_edge"]),
                position_code=str(r["position_code"]),
            )
            for _, r in df[df["_edge"] >= min_edge].iterrows()
        ]
        bets = apply_staking(bets, bankroll, config)

        # Resolve outcomes
        outcome = {(int(r["match_id"]), int(r["player_id"])): int(r["scored_try"])
                   for _, r in df.iterrows()}
        clv = {(int(r["match_id"]), int(r["player_id"])): r.get("consensus_devig_prob", np.nan)
               for _, r in df.iterrows()}

        staked = payout = 0.0
        for b in bets:
            won = outcome.get((b.match_id, b.player_id), 0)
            pay = b.stake * b.odds if won else 0.0
            staked += b.stake
            payout += pay
            cons = clv.get((b.match_id, b.player_id), np.nan)
            per_bet.append({
                "round": rnd, "match_id": b.match_id, "player_id": b.player_id,
                "position": b.position_code, "odds": b.odds, "model_prob": b.model_prob,
                "implied": b.implied_prob, "edge": b.edge, "stake": b.stake,
                "won": won, "payout": pay,
                "clv_proxy": (b.model_prob - cons) if pd.notna(cons) else np.nan,
            })

        bankroll += payout - staked
        per_round.append({
            "round": rnd, "n_bets": len(bets), "staked": staked,
            "payout": payout, "profit": payout - staked, "bankroll": bankroll,
        })

    bet_df = pd.DataFrame(per_bet)
    round_df = pd.DataFrame(per_round)
    total_staked = bet_df["stake"].sum() if not bet_df.empty else 0.0
    total_profit = bet_df["payout"].sum() - total_staked if not bet_df.empty else 0.0

    max_dd = 0.0
    if not round_df.empty:
        pnl = round_df["profit"].cumsum()
        max_dd = float((pnl.cummax() - pnl).max())

    return {
        "edge_mode": edge_mode,
        "price_mode": price_mode,
        "n_bets": 0 if bet_df.empty else len(bet_df),
        "roi": (total_profit / total_staked) if total_staked > 0 else 0.0,
        "profit": total_profit,
        "staked": total_staked,
        "hit_rate": float(bet_df["won"].mean()) if not bet_df.empty else 0.0,
        "avg_odds": float(bet_df["odds"].mean()) if not bet_df.empty else 0.0,
        "avg_edge": float(bet_df["edge"].mean()) if not bet_df.empty else 0.0,
        "avg_clv_proxy": float(bet_df["clv_proxy"].mean()) if not bet_df.empty else 0.0,
        "max_drawdown": max_dd,
        "final_bankroll": bankroll if round_df.empty else float(round_df["bankroll"].iloc[-1]),
        "_bet_df": bet_df,
        "_round_df": round_df,
    }


def hit_rate_by_odds_band(bet_df: pd.DataFrame) -> pd.DataFrame:
    """Calibration check: predicted vs realized hit rate by odds band."""
    if bet_df.empty:
        return pd.DataFrame()
    bands = [(1.0, 2.0), (2.0, 3.0), (3.0, 4.5), (4.5, 7.0), (7.0, 100.0)]
    rows = []
    for lo, hi in bands:
        b = bet_df[(bet_df["odds"] >= lo) & (bet_df["odds"] < hi)]
        if b.empty:
            continue
        rows.append({
            "odds_band": f"{lo:.1f}-{hi:.1f}", "n": len(b),
            "pred_hit": float(b["model_prob"].mean()),
            "real_hit": float(b["won"].mean()),
            "roi": float((b["payout"].sum() - b["stake"].sum()) / b["stake"].sum())
            if b["stake"].sum() > 0 else 0.0,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Card-config grid (the bake-off matrix)
# ---------------------------------------------------------------------------

BACKS = frozenset({"FB", "WG", "CE"})
BACKS_SPINE = frozenset({"FB", "WG", "CE", "FE", "HB"})


def run_card_grid(round_data: dict[int, pd.DataFrame],
                  corrections: dict[str, float],
                  full_min_edge: float) -> list[dict]:
    """Evaluate the realistic-card matrix for the loaded model.

    Compares the current production-style card (full eligible set, devig edge)
    against the restricted card the user is betting this week (backs/spine,
    $2.50-4.50, naive edge), under both flat and quarter-Kelly staking.
    """
    flat = lambda me: BacktestConfig(flat_stake=100.0, min_edge=me)   # noqa: E731
    kelly = lambda me: BacktestConfig(flat_stake=None, min_edge=me)   # noqa: E731

    # name, edge_mode, positions, min_odds, max_odds, staking_factory, min_edge
    grid = [
        ("naive full         kelly", "naive", None,        None, None, kelly, full_min_edge),
        ("naive full         flat ", "naive", None,        None, None, flat,  full_min_edge),
        ("devig full         kelly", "devig", None,        None, None, kelly, full_min_edge),
        ("naive restr2.5-4.5 kelly", "naive", BACKS_SPINE, 2.5,  4.5,  kelly, 0.05),
        ("naive restr2.5-4.5 flat ", "naive", BACKS_SPINE, 2.5,  4.5,  flat,  0.05),
        ("naive backs2.5-4.0 flat ", "naive", BACKS,       2.5,  4.0,  flat,  0.05),
        ("naive backs2.5-4.0 kelly", "naive", BACKS,       2.5,  4.0,  kelly, 0.05),
    ]
    rows = []
    for name, em, pos, lo, hi, stake, me in grid:
        r = simulate(round_data, em, "best", stake(me), corrections, me,
                     min_odds=lo, max_odds=hi, positions=pos)
        r["card"] = name
        rows.append(r)
    return rows


def bootstrap_roi(bet_df: pd.DataFrame, n: int = 3000, seed: int = 42) -> dict:
    """Bootstrap ROI confidence intervals — is the edge real or a small-sample fluke?

    Reports two resamples: bet-level (resamples individual bets; tighter, ignores
    within-round correlation) and round-level block bootstrap (resamples whole
    rounds; honest about correlation but wide with only ~10 rounds).
    """
    if bet_df.empty:
        return {}
    rng = np.random.default_rng(seed)
    profit = (bet_df["payout"] - bet_df["stake"]).to_numpy()
    stake = bet_df["stake"].to_numpy()
    m = len(profit)

    def _roi(idx):
        s = stake[idx].sum()
        return profit[idx].sum() / s if s > 0 else 0.0

    bet_rois = np.array([_roi(rng.integers(0, m, m)) for _ in range(n)])

    rounds = sorted(bet_df["round"].unique())
    by_round = {r: bet_df[bet_df["round"] == r].index.to_numpy() for r in rounds}
    block_rois = []
    for _ in range(n):
        chosen = rng.choice(rounds, len(rounds), replace=True)
        idx = np.concatenate([by_round[r] for r in chosen])
        pos = bet_df.index.get_indexer(idx)
        block_rois.append(_roi(pos))
    block_rois = np.array(block_rois)

    return {
        "bet_p5": np.percentile(bet_rois, 5), "bet_p50": np.percentile(bet_rois, 50),
        "bet_p95": np.percentile(bet_rois, 95), "bet_p_neg": (bet_rois < 0).mean(),
        "blk_p5": np.percentile(block_rois, 5), "blk_p50": np.percentile(block_rois, 50),
        "blk_p95": np.percentile(block_rois, 95), "blk_p_neg": (block_rois < 0).mean(),
    }


def per_position_roi(bet_df: pd.DataFrame) -> pd.DataFrame:
    if bet_df.empty:
        return pd.DataFrame()
    rows = []
    for pos, b in bet_df.groupby("position"):
        s = b["stake"].sum()
        rows.append({"position": pos, "n": len(b), "hit": round(b["won"].mean(), 3),
                     "roi": round((b["payout"].sum() - s) / s, 3) if s > 0 else 0.0})
    return pd.DataFrame(rows).sort_values("roi", ascending=False)


def _print_grid(title: str, rows: list[dict]) -> None:
    print("\n" + "=" * 84)
    print(title)
    print("=" * 84)
    print(f"{'card':<26s} {'ROI':>7s} {'bets':>5s} {'profit':>9s} "
          f"{'hit':>6s} {'avgOdds':>7s} {'avgEdge':>7s} {'maxDD':>8s}")
    print("-" * 84)
    for r in rows:
        print(f"{r['card']:<26s} {r['roi']*100:>6.1f}% {r['n_bets']:>5d} "
              f"${r['profit']:>8.0f} {r['hit_rate']*100:>5.1f}% {r['avg_odds']:>7.2f} "
              f"{r['avg_edge']:>7.3f} ${r['max_drawdown']:>7.0f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Real-odds 2026 ATS backtest")
    parser.add_argument("--no-rebuild", action="store_true",
                        help="Use cached full 2026 store if present")
    parser.add_argument("--fast", action="store_true",
                        help="Use CalibratedGBM instead of the production ensemble")
    parser.add_argument("--min-round", type=int, default=5,
                        help="First 2026 round to bet (default 5: enough rolling history)")
    parser.add_argument("--min-edge", type=float, default=MIN_EDGE_THRESHOLD,
                        help="Minimum edge to bet")
    parser.add_argument("--flat-stake", type=float, default=None,
                        help="Flat stake per bet (else quarter-Kelly)")
    parser.add_argument("--grid", action="store_true",
                        help="Run the realistic-card bake-off matrix instead of the default report")
    parser.add_argument("--validate", action="store_true",
                        help="Bootstrap CIs + per-round/position stability for the headline cards")
    args = parser.parse_args()

    conn = get_connection(DB_PATH)

    # Per-bookmaker margin corrections, computed from the 2026 odds themselves
    corrections = compute_bookmaker_margins(conn, TARGET_SEASON)
    corrections = {bk: get_bookmaker_correction(bk) for bk in
                   {*corrections.keys(), "sportsbet", "tab", "ladbrokes_au", "betr_au",
                    "betright", "pointsbetau", "tabtouch", "unibet"}}
    LOGGER.info("Bookmaker corrections: %s", corrections)

    train_stores = load_train_stores()
    target_store = build_target_store(conn, rebuild=not args.no_rebuild)

    round_data, books = predict_rounds(
        train_stores, target_store, conn,
        fast=args.fast, min_round=args.min_round, corrections=corrections,
    )
    if not round_data:
        LOGGER.error("No rounds with both predictions and odds — aborting")
        conn.close()
        return

    if args.validate:
        model_label = "CalibratedGBM" if args.fast else "Production ensemble"
        cards = [
            ("naive full flat", "naive", None, None, None),
            ("naive restr2.5-4.5 flat", "naive", BACKS_SPINE, 2.5, 4.5),
            ("naive backs2.5-4.0 flat", "naive", BACKS, 2.5, 4.0),
        ]
        print("\n" + "=" * 84)
        print(f"VALIDATION — model={model_label}, flat stake, R{args.min_round}+ "
              f"(is the edge real or a small-sample fluke?)")
        print("=" * 84)
        for name, em, pos, lo, hi in cards:
            r = simulate(round_data, em, "best",
                         BacktestConfig(flat_stake=100.0, min_edge=0.05),
                         corrections, 0.05, min_odds=lo, max_odds=hi, positions=pos)
            bs = bootstrap_roi(r["_bet_df"])
            print(f"\n{name}: ROI={r['roi']*100:+.1f}%  n={r['n_bets']}  hit={r['hit_rate']*100:.1f}%")
            if bs:
                print(f"  bet-bootstrap   median={bs['bet_p50']*100:+.1f}%  "
                      f"90% CI=[{bs['bet_p5']*100:+.1f}%, {bs['bet_p95']*100:+.1f}%]  "
                      f"P(ROI<0)={bs['bet_p_neg']*100:.0f}%")
                print(f"  round-bootstrap median={bs['blk_p50']*100:+.1f}%  "
                      f"90% CI=[{bs['blk_p5']*100:+.1f}%, {bs['blk_p95']*100:+.1f}%]  "
                      f"P(ROI<0)={bs['blk_p_neg']*100:.0f}%")
                ppr = per_position_roi(r["_bet_df"])
                if not ppr.empty:
                    print("  by position:", "  ".join(
                        f"{row['position']}:{row['roi']*100:+.0f}%(n{row['n']})"
                        for _, row in ppr.iterrows()))
        conn.close()
        return

    if args.grid:
        model_label = "CalibratedGBM" if args.fast else "Production ensemble"
        grid_rows = run_card_grid(round_data, corrections, args.min_edge)
        _print_grid(f"CARD BAKE-OFF — model={model_label} (best-of-8 real prices, R{args.min_round}+)",
                    grid_rows)
        # Calibration for the restricted naive flat card (the one we'd bet)
        restr = next((r for r in grid_rows if r["card"].startswith("naive restr2.5-4.5 flat")), None)
        if restr is not None and not restr["_bet_df"].empty:
            print("\nCalibration — naive restr2.5-4.5 flat (the card we'd bet):")
            print(hit_rate_by_odds_band(restr["_bet_df"]).to_string(index=False))
        conn.close()
        return

    config = BacktestConfig(flat_stake=args.flat_stake, min_edge=args.min_edge)

    # Headline configs: naive vs devigged on best-of-8
    headline = [
        simulate(round_data, "naive", "best", config, corrections, args.min_edge),
        simulate(round_data, "devig", "best", config, corrections, args.min_edge),
    ]
    # Single-book naive ROI (line-shopping premium analysis)
    single = [simulate(round_data, "naive", bk, config, corrections, args.min_edge)
              for bk in books]

    _print_table("HEADLINE — best-of-8 line-shopped (naive vs devigged edge)", headline)
    _print_table("SINGLE-BOOK — naive edge (vs best-of-8 above)",
                 sorted(single, key=lambda r: r["roi"], reverse=True))

    # Per-round + calibration for the honest headline config (naive, best)
    naive_best = headline[0]
    print("\n" + "=" * 78)
    print("PER-ROUND P&L — naive edge, best-of-8 (the honest number)")
    print("=" * 78)
    rdf = naive_best["_round_df"]
    if not rdf.empty:
        print(rdf.to_string(index=False))
    print("\nHIT RATE BY ODDS BAND (calibration) — naive edge, best-of-8")
    cal = hit_rate_by_odds_band(naive_best["_bet_df"])
    if not cal.empty:
        print(cal.to_string(index=False))

    print("\n" + "=" * 78)
    print("DECISION")
    print("=" * 78)
    nb, db = headline[0]["roi"] * 100, headline[1]["roi"] * 100
    print(f"  Naive-edge ROI (best-of-8):    {nb:+.1f}%  over {headline[0]['n_bets']} bets")
    print(f"  Devigged-edge ROI (best-of-8): {db:+.1f}%  over {headline[1]['n_bets']} bets")
    print(f"  Avg CLV proxy (naive, best):   {naive_best['avg_clv_proxy']:+.4f}  "
          f"(NOT true line-movement CLV — single pre-kick snapshot only)")
    if nb <= 0 < db:
        print("  ⚠️  Naive ROI <= 0 but devigged > 0 → edge is likely a DEVIG ARTIFACT. "
              "Do NOT scale stakes.")
    elif nb > 0:
        print("  ✅ Edge survives the posted price (naive ROI > 0). Proceed with sized caution.")
    else:
        print("  ❌ No edge on real prices under current model/threshold.")

    conn.close()


def _print_table(title: str, results: list[dict]) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)
    print(f"{'edge':>6s} {'price':>13s} {'ROI':>7s} {'bets':>5s} {'profit':>9s} "
          f"{'hit':>6s} {'avgOdds':>7s} {'avgEdge':>7s} {'maxDD':>8s}")
    print("-" * 78)
    for r in results:
        print(f"{r['edge_mode']:>6s} {r['price_mode']:>13s} {r['roi']*100:>6.1f}% "
              f"{r['n_bets']:>5d} ${r['profit']:>8.0f} {r['hit_rate']*100:>5.1f}% "
              f"{r['avg_odds']:>7.2f} {r['avg_edge']:>7.3f} ${r['max_drawdown']:>7.0f}")


if __name__ == "__main__":
    main()
