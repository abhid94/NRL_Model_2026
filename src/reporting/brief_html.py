"""Render the matchup brief HTML by composing pack + amplifier + slate output.

Public entry point: ``render_matchup_brief(round_number, pack_df, predictions_df,
                                            output_path)`` which:

1. Filters the pack to the upcoming round.
2. Joins to the predictions frame.
3. Applies the amplifier vectorised.
4. Builds the 4 round-wide slates.
5. Composes per-game card context dicts (with embedded SVG charts).
6. Renders the ``matchup_brief.html.j2`` template.
7. Writes the HTML file.
"""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path
from typing import Iterable

import jinja2
import numpy as np
import pandas as pd

from .brief_charts import (
    render_edge_cross_product_chart,
    render_environment_forecast_gauge,
    render_jersey_concede_heatmap,
    render_slate_hit_distribution,
    render_team_attack_distribution,
)
from .matchup_amplifier import apply_amplifier_to_dataframe
from .slate_builder import (
    SLATE_NAMES,
    Slate,
    build_round_slates,
    compute_partial_hit_probs,
    compute_slate_hit_distribution,
)

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_DIR = ROOT / "templates"
TEMPLATE_NAME = "matchup_brief.html.j2"

JERSEY_SLOTS_FOR_HEATMAP = (1, 2, 3, 4, 5, 6, 7, 11, 12, 13)


def render_matchup_brief(
    *,
    round_number: int,
    pack_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    output_path: Path,
    teams_lookup: dict[int, str] | None = None,
) -> Path:
    """Render the round's brief HTML and persist it."""
    round_pack = pack_df[pack_df["round_number"] == round_number].copy()
    if round_pack.empty:
        raise ValueError(f"No pack rows for round_number={round_number}")

    # Drop any synthetic-only rows (no team_lists.match_id mapping) — kept only
    # rows that have a starting jersey 1-17.
    round_pack = round_pack.dropna(subset=["jersey_number"]).copy()

    # Merge predictions <- pack on (match_id, player_id). Predictions carry the
    # model_prob/edge/best_odds; pack contributes the matchup signal.
    keys = ["match_id", "player_id"]
    pack_cols_to_attach = [
        c
        for c in round_pack.columns
        if c not in keys
        and c not in ("squad_id", "round_number", "home_squad_id", "away_squad_id")
    ]
    merged = predictions_df.merge(
        round_pack[keys + pack_cols_to_attach],
        on=keys,
        how="inner",
        suffixes=("", "_pack"),
    )
    if "jersey_number" not in merged.columns and "jersey_number_pack" in merged.columns:
        merged = merged.rename(columns={"jersey_number_pack": "jersey_number"})

    # Apply amplifier
    amplified = apply_amplifier_to_dataframe(merged, model_edge_col="edge")

    # Build slates
    slates_dict = build_round_slates(amplified)

    # Game-level grouping
    games = _build_game_contexts(
        round_pack=round_pack,
        amplified=amplified,
        teams_lookup=teams_lookup or _derive_teams_lookup(amplified),
    )

    # Slate context for template
    slate_ctx = _build_slate_contexts(slates_dict, amplified, teams_lookup or _derive_teams_lookup(amplified))

    env = jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=jinja2.select_autoescape(["html"]),
        undefined=jinja2.StrictUndefined,
    )
    template = env.get_template(TEMPLATE_NAME)

    html = template.render(
        round_number=round_number,
        generated_at=dt.datetime.now().strftime("%Y-%m-%d %H:%M %Z").strip(),
        pack_rows=len(pack_df),
        pack_cols=pack_df.shape[1],
        slates=slate_ctx,
        games=games,
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    logger.info("Wrote brief HTML (%d games, %d slates) to %s", len(games), len(slate_ctx), output_path)
    return output_path


def _derive_teams_lookup(amplified: pd.DataFrame) -> dict[int, str]:
    """Build squad_id → squad_name from the predictions frame."""
    lookup: dict[int, str] = {}
    if "squad_id" in amplified.columns and "squad_name" in amplified.columns:
        for sid, sname in amplified[["squad_id", "squad_name"]].drop_duplicates().itertuples(index=False):
            lookup[int(sid)] = str(sname)
    return lookup


def _build_game_contexts(
    *,
    round_pack: pd.DataFrame,
    amplified: pd.DataFrame,
    teams_lookup: dict[int, str],
) -> list[dict]:
    games: list[dict] = []
    for match_id, mrows in round_pack.groupby("match_id"):
        first_row = mrows.iloc[0]
        home_squad = int(first_row["home_squad_id"])
        away_squad = int(first_row["away_squad_id"])
        home_team = teams_lookup.get(home_squad, f"squad{home_squad}")
        away_team = teams_lookup.get(away_squad, f"squad{away_squad}")

        home_view = mrows[mrows["squad_id"] == home_squad].iloc[0] if (mrows["squad_id"] == home_squad).any() else first_row
        away_view = mrows[mrows["squad_id"] == away_squad].iloc[0] if (mrows["squad_id"] == away_squad).any() else first_row

        home_attack = {
            "left": float(home_view.get("team_tries_pct_left_edge", 0.0) or 0.0),
            "middle": float(home_view.get("team_tries_pct_middle", 0.0) or 0.0),
            "right": float(home_view.get("team_tries_pct_right_edge", 0.0) or 0.0),
        }
        away_attack = {
            "left": float(away_view.get("team_tries_pct_left_edge", 0.0) or 0.0),
            "middle": float(away_view.get("team_tries_pct_middle", 0.0) or 0.0),
            "right": float(away_view.get("team_tries_pct_right_edge", 0.0) or 0.0),
        }
        # opp_tries_conceded columns on home_view represent what the AWAY team
        # (home's opponent) concedes, so they describe AWAY's defence.
        away_concede = {
            "left": float(home_view.get("opp_tries_conceded_pct_left_edge", 0.0) or 0.0),
            "middle": float(home_view.get("opp_tries_conceded_pct_middle", 0.0) or 0.0),
            "right": float(home_view.get("opp_tries_conceded_pct_right_edge", 0.0) or 0.0),
        }
        home_concede = {
            "left": float(away_view.get("opp_tries_conceded_pct_left_edge", 0.0) or 0.0),
            "middle": float(away_view.get("opp_tries_conceded_pct_middle", 0.0) or 0.0),
            "right": float(away_view.get("opp_tries_conceded_pct_right_edge", 0.0) or 0.0),
        }
        away_jersey_concede = {
            j: float(home_view.get(f"opp_tries_conceded_by_jersey_{j}", 0.0) or 0.0)
            for j in JERSEY_SLOTS_FOR_HEATMAP
        }
        home_jersey_concede = {
            j: float(away_view.get(f"opp_tries_conceded_by_jersey_{j}", 0.0) or 0.0)
            for j in JERSEY_SLOTS_FOR_HEATMAP
        }

        expected_tries = float(home_view.get("expected_match_total_tries", 0.0) or 0.0)
        # Display the BLENDED margin (tries-math + form differential) so the
        # number matches the blowout flag. Falls back to the simple tries-math
        # margin if effective_match_margin_tries is not present (older packs).
        effective_margin = home_view.get("effective_match_margin_tries")
        if pd.isna(effective_margin) or effective_margin is None:
            effective_margin = home_view.get("expected_match_margin_tries", 0.0)
        expected_margin = float(effective_margin or 0.0)
        blowout = str(home_view.get("blowout_risk_flag", "LOW"))

        match_amp_rows = amplified[amplified["match_id"] == match_id].copy()
        match_amp_rows = match_amp_rows.sort_values("effective_edge_pp", ascending=False)
        surfaced = match_amp_rows[match_amp_rows["pick_tier"] == "surfaced"].head(6)
        downgraded = match_amp_rows[match_amp_rows["pick_tier"] != "surfaced"]
        downgraded = downgraded[downgraded["model_edge_pp"] >= 8.0].head(8)

        # Pure "who will score?" ranking — every player in the match's team
        # lists sorted by raw model probability. Ignores odds/value entirely;
        # answers "if I had to pick a scorer with no betting market, who?"
        most_likely_rows = match_amp_rows.sort_values(
            "model_prob", ascending=False
        )

        games.append(
            {
                "match_id": int(match_id),
                "home_team": home_team,
                "away_team": away_team,
                "home_squad_id": home_squad,
                "away_squad_id": away_squad,
                "venue": str(first_row.get("venue_name", "")),
                "kickoff": str(first_row.get("local_start_time", "")),
                "blowout_flag": blowout,
                "environment_gauge_svg": render_environment_forecast_gauge(
                    expected_tries=expected_tries,
                    expected_margin=expected_margin,
                    blowout_flag=blowout,
                    home_team=home_team,
                    away_team=away_team,
                ),
                "edge_chart_svg": render_edge_cross_product_chart(
                    home_team=home_team,
                    away_team=away_team,
                    home_attack_pct=home_attack,
                    away_concede_pct=away_concede,
                    away_attack_pct=away_attack,
                    home_concede_pct=home_concede,
                ),
                "attack_distribution_svg": render_team_attack_distribution(
                    team_name=home_team,
                    home_attack=home_attack,
                    away_attack=away_attack,
                ),
                "jersey_heatmap_home_svg": render_jersey_concede_heatmap(
                    team_name=f"{away_team} (vs {home_team} attackers)",
                    concede_by_jersey=away_jersey_concede,
                ),
                "jersey_heatmap_away_svg": render_jersey_concede_heatmap(
                    team_name=f"{home_team} (vs {away_team} attackers)",
                    concede_by_jersey=home_jersey_concede,
                ),
                "surfaced_picks": [_row_to_pick(r) for _, r in surfaced.iterrows()],
                "downgraded_picks": [_row_to_pick(r) for _, r in downgraded.iterrows()],
                "most_likely_picks": [_row_to_pick(r) for _, r in most_likely_rows.iterrows()],
            }
        )

    return games


def _row_to_pick(row: pd.Series) -> dict:
    return {
        "player_id": int(row.get("player_id", 0)),
        "player_name": str(row.get("player_name", "")),
        "squad_name": str(row.get("squad_name", "")),
        "position_code": str(row.get("position_code", "")),
        "jersey_number": int(row.get("jersey_number", 0)) if pd.notna(row.get("jersey_number")) else 0,
        "best_odds": float(row.get("best_odds", 0.0) or 0.0),
        "model_prob": float(row.get("model_prob", 0.0) or 0.0),
        "model_edge_pp": float(row.get("model_edge_pp", 0.0) or 0.0),
        "amplifier": float(row.get("amplifier", 1.0) or 1.0),
        "effective_edge_pp": float(row.get("effective_edge_pp", 0.0) or 0.0),
        "pick_tier": str(row.get("pick_tier", "skipped")),
    }


def _build_slate_contexts(
    slates: dict[str, Slate],
    amplified: pd.DataFrame,
    teams_lookup: dict[int, str],
) -> dict:
    """Decorate each slate with hit distribution SVG and partial-hit pills."""
    ctx: dict[str, dict] = {}
    match_to_label = {
        m: f"{teams_lookup.get(int(amplified[amplified['match_id'] == m]['home_squad_id'].iloc[0]) if 'home_squad_id' in amplified.columns else 0, '?')}"
            f" v {teams_lookup.get(int(amplified[amplified['match_id'] == m]['opponent_squad_id'].iloc[0]) if 'opponent_squad_id' in amplified.columns else 0, '?')}"
        if 'home_squad_id' in amplified.columns
        else f"match {m}"
        for m in amplified["match_id"].unique()
    }
    # Simpler labels:
    match_labels: dict[int, str] = {}
    for mid in amplified["match_id"].unique():
        slice_ = amplified[amplified["match_id"] == mid].iloc[0]
        match_labels[int(mid)] = f"{slice_.get('squad_name','?')} v opp"

    for name, slate in slates.items():
        partial = compute_partial_hit_probs(slate)
        pmf = compute_slate_hit_distribution(slate)
        expected_hits = sum(k * p for k, p in pmf.items()) if pmf else 0.0
        avg_prob = slate.avg_model_prob
        ctx[name] = {
            "name": name,
            "combined_odds": slate.combined_odds,
            "avg_model_prob_pct": round(avg_prob * 100, 1),
            "expected_hits": round(expected_hits, 2),
            "partial_hits": [
                (n, round(partial.get(f"ge_{n}", 0.0) * 100, 1))
                for n in (4, 5, 6, 7, 8)
            ],
            "hit_dist_svg": render_slate_hit_distribution(
                slate_name=name, hit_pmf=pmf, combined_odds=slate.combined_odds
            ),
            "legs": [
                {
                    "match_id": leg.match_id,
                    "game_label": _game_label(amplified, leg.match_id, teams_lookup),
                    "player_name": leg.player_name,
                    "squad_name": leg.squad_name,
                    "position_code": leg.position_code,
                    "jersey_number": leg.jersey_number,
                    "odds": leg.odds,
                    "bookmaker": leg.bookmaker,
                    "model_prob": leg.model_prob,
                    "edge_pp": leg.edge_pp,
                    "amplifier": leg.amplifier,
                    "effective_edge_pp": leg.effective_edge_pp,
                }
                for leg in slate.legs
            ],
        }
    return ctx


def _game_label(amplified: pd.DataFrame, match_id: int, teams_lookup: dict[int, str]) -> str:
    rows = amplified[amplified["match_id"] == match_id]
    if rows.empty:
        return f"match {match_id}"
    home_id = int(rows.iloc[0].get("home_squad_id", 0)) if "home_squad_id" in rows.columns else 0
    away_id = int(rows.iloc[0].get("opponent_squad_id", 0)) if int(rows.iloc[0].get("squad_id", 0)) == home_id else int(rows.iloc[0].get("squad_id", 0))
    home_name = teams_lookup.get(home_id, "Home")
    away_name = teams_lookup.get(away_id, "Away")
    return f"{home_name} v {away_name}"
