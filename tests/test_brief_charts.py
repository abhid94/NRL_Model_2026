"""Smoke tests for chart functions — verify SVG output, not pixel-perfect."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reporting.brief_charts import (
    render_edge_cross_product_chart,
    render_environment_forecast_gauge,
    render_jersey_concede_heatmap,
    render_pick_amplifier_bar,
    render_slate_hit_distribution,
    render_team_attack_distribution,
)


def test_edge_cross_product_chart_returns_svg() -> None:
    svg = render_edge_cross_product_chart(
        home_team="Dolphins",
        away_team="Bulldogs",
        home_attack_pct={"left": 0.29, "middle": 0.18, "right": 0.41},
        away_concede_pct={"left": 0.12, "middle": 0.48, "right": 0.36},
        away_attack_pct={"left": 0.30, "middle": 0.30, "right": 0.40},
        home_concede_pct={"left": 0.20, "middle": 0.40, "right": 0.40},
    )
    assert "<svg" in svg
    assert "Dolphins" in svg
    assert "Bulldogs" in svg


def test_jersey_heatmap_returns_svg() -> None:
    svg = render_jersey_concede_heatmap(
        team_name="Bulldogs",
        concede_by_jersey={1: 0.5, 2: 0.9, 3: 0.6, 4: 0.3, 5: 0.4, 6: 0.5, 7: 0.1, 11: 0.2, 12: 0.3, 13: 0.5},
    )
    assert "<svg" in svg


def test_environment_gauge_returns_svg() -> None:
    svg = render_environment_forecast_gauge(
        expected_tries=8.5,
        expected_margin=2.7,
        blowout_flag="HIGH",
        home_team="Dolphins",
        away_team="Bulldogs",
    )
    assert "<svg" in svg
    assert "Dolphins" in svg


def test_pick_amplifier_bar_returns_svg() -> None:
    svg = render_pick_amplifier_bar(
        player_label="Lemuelu #11 SR",
        model_edge_pp=15.7,
        amplifier=0.71,
        effective_edge_pp=11.1,
    )
    assert "<svg" in svg


def test_slate_hit_distribution_returns_svg() -> None:
    pmf = {k: 0.125 for k in range(9)}
    svg = render_slate_hit_distribution(slate_name="CHALK", hit_pmf=pmf, combined_odds=80.0)
    assert "<svg" in svg
    assert "CHALK" in svg


def test_team_attack_distribution_returns_svg() -> None:
    svg = render_team_attack_distribution(
        team_name="Cowboys",
        home_attack={"left": 0.4, "middle": 0.2, "right": 0.4},
        away_attack={"left": 0.3, "middle": 0.3, "right": 0.4},
    )
    assert "<svg" in svg
    assert "Cowboys" in svg
