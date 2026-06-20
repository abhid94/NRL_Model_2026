"""Run walk-forward ROI backtests comparing old vs new model configs.

Rebuilds feature stores with new features (weather, devigging etc.),
then runs backtests on 2024 and 2025 with multiple configurations.

Usage:
    python scripts/run_roi_backtest.py
    python scripts/run_roi_backtest.py --no-rebuild   # use cached features
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from src.config import DB_PATH, FEATURE_STORE_DIR
from src.db import get_connection
from src.evaluation.backtest import BacktestConfig, BacktestResult, run_backtest
from src.features.feature_store import build_feature_store, save_feature_store
from src.models.baseline import MarketBlendedStrategy, ModelEdgeStrategy
from src.models.calibration import CalibratedModel
from src.models.gbm import GBMModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
LOGGER = logging.getLogger(__name__)


def rebuild_feature_stores() -> dict[int, pd.DataFrame]:
    """Rebuild feature stores for 2024 and 2025 with all new features."""
    conn = get_connection(DB_PATH)
    stores = {}
    for year in [2024, 2025]:
        LOGGER.info("Rebuilding feature store for %d...", year)
        df = build_feature_store(conn, year)
        path = str(FEATURE_STORE_DIR / f"feature_store_{year}.parquet")
        save_feature_store(df, path)
        stores[year] = df
        LOGGER.info("  %d: %d rows x %d cols", year, len(df), len(df.columns))
    conn.close()
    return stores


def load_feature_stores() -> dict[int, pd.DataFrame]:
    """Load cached feature stores."""
    stores = {}
    for year in [2024, 2025]:
        path = FEATURE_STORE_DIR / f"feature_store_{year}.parquet"
        if path.exists():
            stores[year] = pd.read_parquet(path)
            LOGGER.info("Loaded %d: %d rows x %d cols", year, len(stores[year]), len(stores[year].columns))
        else:
            LOGGER.error("Feature store not found: %s", path)
            sys.exit(1)
    return stores


def run_config(
    name: str,
    feature_store: pd.DataFrame,
    model: "BaseModel",
    strategy: "BaseStrategy",
    config: BacktestConfig,
) -> dict:
    """Run a single backtest config and return summary."""
    result = run_backtest(feature_store, strategy, model=model, config=config, min_round=5)
    summary = result.summary()
    summary["config_name"] = name

    # Per-season breakdown
    round_df = result.to_round_dataframe()
    for season in [2024, 2025]:
        s_df = round_df[round_df["season"] == season]
        if not s_df.empty:
            staked = s_df["total_staked"].sum()
            profit = s_df["profit"].sum()
            summary[f"roi_{season}"] = profit / staked if staked > 0 else 0.0
            summary[f"bets_{season}"] = int(s_df["n_bets"].sum())
            summary[f"profit_{season}"] = profit
        else:
            summary[f"roi_{season}"] = 0.0
            summary[f"bets_{season}"] = 0
            summary[f"profit_{season}"] = 0.0

    return summary


def main():
    parser = argparse.ArgumentParser(description="ROI backtest comparison")
    parser.add_argument("--no-rebuild", action="store_true", help="Skip feature store rebuild")
    args = parser.parse_args()

    # Step 1: Load or rebuild features
    if args.no_rebuild:
        stores = load_feature_stores()
    else:
        stores = rebuild_feature_stores()

    combined = pd.concat(stores.values(), ignore_index=True)
    LOGGER.info("Combined: %d rows x %d cols", len(combined), len(combined.columns))

    # Step 2: Define configs to test
    flat_config = BacktestConfig(flat_stake=100.0)
    kelly_config = BacktestConfig()

    configs = [
        # --- Baseline (Phase 5B best) ---
        (
            "Baseline (Phase5B)",
            CalibratedModel(
                GBMModel(n_estimators=150, max_depth=4, reg_alpha=3.0, reg_lambda=3.0, min_child_samples=80),
                method="sigmoid", cal_rounds=5,
            ),
            MarketBlendedStrategy(alpha=0.25, min_edge=0.03),
            flat_config,
        ),
        # --- New: BBQ calibration ---
        (
            "BBQ Calibration",
            CalibratedModel(
                GBMModel(n_estimators=150, max_depth=4, reg_alpha=3.0, reg_lambda=3.0, min_child_samples=80),
                method="bbq", cal_rounds=5,
            ),
            MarketBlendedStrategy(alpha=0.25, min_edge=0.03),
            flat_config,
        ),
        # --- New: ENIR calibration ---
        (
            "ENIR Calibration",
            CalibratedModel(
                GBMModel(n_estimators=150, max_depth=4, reg_alpha=3.0, reg_lambda=3.0, min_child_samples=80),
                method="enir", cal_rounds=5,
            ),
            MarketBlendedStrategy(alpha=0.25, min_edge=0.03),
            flat_config,
        ),
        # --- New: Optuna params + sigmoid ---
        (
            "Optuna Params",
            CalibratedModel(
                GBMModel(
                    n_estimators=397, max_depth=8, learning_rate=0.187,
                    min_child_samples=66, subsample=0.512, colsample_bytree=0.354,
                    reg_alpha=0.057, reg_lambda=1.587,
                ),
                method="sigmoid", cal_rounds=5,
            ),
            MarketBlendedStrategy(alpha=0.25, min_edge=0.03),
            flat_config,
        ),
        # --- ModelEdge strategy variants ---
        (
            "ModelEdge 3pp",
            CalibratedModel(
                GBMModel(n_estimators=150, max_depth=4, reg_alpha=3.0, reg_lambda=3.0, min_child_samples=80),
                method="sigmoid", cal_rounds=5,
            ),
            ModelEdgeStrategy(min_edge=0.03),
            flat_config,
        ),
        (
            "ModelEdge 5pp",
            CalibratedModel(
                GBMModel(n_estimators=150, max_depth=4, reg_alpha=3.0, reg_lambda=3.0, min_child_samples=80),
                method="sigmoid", cal_rounds=5,
            ),
            ModelEdgeStrategy(min_edge=0.05),
            flat_config,
        ),
        # --- Baseline with Kelly staking ---
        (
            "Baseline Kelly",
            CalibratedModel(
                GBMModel(n_estimators=150, max_depth=4, reg_alpha=3.0, reg_lambda=3.0, min_child_samples=80),
                method="sigmoid", cal_rounds=5,
            ),
            MarketBlendedStrategy(alpha=0.25, min_edge=0.03),
            kelly_config,
        ),
    ]

    # Step 3: Run all configs
    results = []
    for name, model, strategy, config in configs:
        LOGGER.info("=" * 60)
        LOGGER.info("Running: %s", name)
        LOGGER.info("=" * 60)
        try:
            summary = run_config(name, combined, model, strategy, config)
            results.append(summary)
            LOGGER.info(
                "  %s: ROI=%.1f%%, Bets=%d, Profit=$%.0f (2024: %.1f%%, 2025: %.1f%%)",
                name, summary["roi"] * 100, summary["n_bets"], summary["profit"],
                summary.get("roi_2024", 0) * 100, summary.get("roi_2025", 0) * 100,
            )
        except Exception as exc:
            LOGGER.error("  FAILED: %s", exc)
            import traceback
            traceback.print_exc()

    # Step 4: Print comparison table
    if results:
        print("\n" + "=" * 100)
        print("BACKTEST COMPARISON — 2024+2025 Walk-Forward")
        print("=" * 100)
        print(
            f"{'Config':<25s} {'ROI':>7s} {'Bets':>6s} {'Profit':>9s} "
            f"{'ROI 2024':>9s} {'ROI 2025':>9s} {'MaxDD':>8s} {'HitRate':>8s}"
        )
        print("-" * 100)
        for r in sorted(results, key=lambda x: x["roi"], reverse=True):
            print(
                f"{r['config_name']:<25s} {r['roi']*100:>6.1f}% {r['n_bets']:>6d} "
                f"${r['profit']:>8.0f} {r.get('roi_2024', 0)*100:>8.1f}% "
                f"{r.get('roi_2025', 0)*100:>8.1f}% ${r.get('max_drawdown', 0):>7.0f} "
                f"{r.get('hit_rate', 0)*100:>6.1f}%"
            )
        print("=" * 100)


if __name__ == "__main__":
    main()
