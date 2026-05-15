"""Matplotlib-SVG chart functions for the HTML matchup brief.

Each function returns an inline SVG string so the HTML brief embeds the
chart without external file references. The matplotlib backend is forced
to ``Agg`` to avoid GUI dependencies in headless / CI runs.

All charts default to a small fixed figsize so the brief stays scannable
in a 1200px-wide layout. Colour palette is deliberately limited (3
accent colours + greys) so the brief reads cleanly when printed.
"""

from __future__ import annotations

import io
import logging
from typing import Iterable, Mapping

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

logger = logging.getLogger(__name__)

# Colour palette
ATTACK_COLOUR = "#2563eb"  # blue
DEFENCE_COLOUR = "#dc2626"  # red
NEUTRAL_COLOUR = "#9ca3af"  # grey
SURFACED_COLOUR = "#16a34a"  # green
DOWNGRADED_COLOUR = "#ea580c"  # orange


def _fig_to_svg(fig: plt.Figure) -> str:
    """Render the figure to an inline SVG string and close it."""
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    svg = buf.getvalue()
    # Strip the XML declaration so the SVG can be inlined inside HTML.
    if svg.startswith("<?xml"):
        svg = svg.split("?>", 1)[1].lstrip()
    return svg


def render_edge_cross_product_chart(
    *,
    home_team: str,
    away_team: str,
    home_attack_pct: Mapping[str, float],
    away_concede_pct: Mapping[str, float],
    away_attack_pct: Mapping[str, float] | None = None,
    home_concede_pct: Mapping[str, float] | None = None,
) -> str:
    """Paired horizontal bars: attack share vs concede share per edge.

    The user-facing read: a tall blue bar paired with a tall red bar means
    "this team attacks this edge AND the opponent concedes this edge" =
    matchup mismatch.
    """
    edges = ["left", "middle", "right"]

    has_reverse = away_attack_pct is not None and home_concede_pct is not None
    rows = 2 if has_reverse else 1

    fig, axes = plt.subplots(rows, 1, figsize=(8, 2.6 * rows), squeeze=False)

    def _plot(ax: plt.Axes, attack: Mapping[str, float], concede: Mapping[str, float], title: str) -> None:
        y = np.arange(len(edges))
        att = np.array([attack.get(e, 0.0) or 0.0 for e in edges]) * 100.0
        defn = np.array([concede.get(e, 0.0) or 0.0 for e in edges]) * 100.0
        ax.barh(y - 0.18, att, height=0.36, color=ATTACK_COLOUR, label="attack share")
        ax.barh(y + 0.18, defn, height=0.36, color=DEFENCE_COLOUR, label="concede share")
        ax.set_yticks(y)
        ax.set_yticklabels([e.upper() for e in edges])
        ax.set_xlim(0, max(60, max(att.max(), defn.max()) + 8))
        ax.set_xlabel("% of last-5-game tries")
        ax.set_title(title, fontsize=10, loc="left")
        ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        # Annotate cross-product
        for i, edge in enumerate(edges):
            cp = (attack.get(edge, 0.0) or 0.0) * (concede.get(edge, 0.0) or 0.0)
            ax.text(
                max(att[i], defn[i]) + 1.2,
                y[i],
                f"score = {cp:.3f}",
                va="center",
                fontsize=8,
                color="#4b5563",
            )

    _plot(axes[0, 0], home_attack_pct, away_concede_pct, f"{home_team} attack × {away_team} concede")
    if has_reverse:
        _plot(axes[1, 0], away_attack_pct, home_concede_pct, f"{away_team} attack × {home_team} concede")

    fig.tight_layout()
    return _fig_to_svg(fig)


def render_jersey_concede_heatmap(
    *,
    team_name: str,
    concede_by_jersey: Mapping[int, float],
) -> str:
    """Heatmap of opponent tries conceded per jersey slot 1..7,11,12,13."""
    jerseys = [1, 2, 3, 4, 5, 6, 7, 11, 12, 13]
    values = np.array([(concede_by_jersey.get(j, 0.0) or 0.0) for j in jerseys])
    fig, ax = plt.subplots(figsize=(8, 1.6))
    arr = values.reshape(1, -1)
    im = ax.imshow(arr, aspect="auto", cmap="Reds")
    ax.set_yticks([])
    ax.set_xticks(range(len(jerseys)))
    ax.set_xticklabels([f"#{j}" for j in jerseys], fontsize=9)
    ax.set_title(
        f"{team_name} tries conceded per jersey slot (rolling 5, Bayesian-shrunk)",
        fontsize=10,
        loc="left",
    )
    for i, v in enumerate(values):
        ax.text(
            i,
            0,
            f"{v:.2f}",
            ha="center",
            va="center",
            fontsize=8,
            color="black" if v < values.mean() * 1.2 else "white",
        )
    fig.colorbar(im, ax=ax, shrink=0.6, label="tries / 5g")
    return _fig_to_svg(fig)


def render_environment_forecast_gauge(
    *,
    expected_tries: float,
    expected_margin: float,
    blowout_flag: str,
    home_team: str,
    away_team: str,
) -> str:
    """KPI-tile-style summary of the projected match environment."""
    fig, ax = plt.subplots(figsize=(8, 1.8))
    ax.axis("off")

    flag_colour = {"LOW": SURFACED_COLOUR, "MED": "#ca8a04", "HIGH": DOWNGRADED_COLOUR}.get(
        str(blowout_flag), NEUTRAL_COLOUR
    )

    # Three tiles
    tile_y = 0.5
    tile_width = 0.30
    gap = 0.04
    starts = [0.02, 0.02 + tile_width + gap, 0.02 + 2 * (tile_width + gap)]

    def tile(x_start: float, title: str, value: str, colour: str) -> None:
        ax.add_patch(
            plt.Rectangle(
                (x_start, tile_y - 0.40),
                tile_width,
                0.80,
                facecolor=colour,
                alpha=0.15,
                edgecolor=colour,
                linewidth=1.5,
                transform=ax.transAxes,
            )
        )
        ax.text(
            x_start + tile_width / 2,
            tile_y + 0.18,
            title,
            ha="center",
            va="center",
            fontsize=9,
            color="#374151",
            transform=ax.transAxes,
        )
        ax.text(
            x_start + tile_width / 2,
            tile_y - 0.20,
            value,
            ha="center",
            va="center",
            fontsize=15,
            color=colour,
            fontweight="bold",
            transform=ax.transAxes,
        )

    margin_team = home_team if expected_margin >= 0 else away_team
    margin_text = f"{margin_team} +{abs(expected_margin):.1f} tries"
    tile(starts[0], "Expected Tries", f"{expected_tries:.1f}", "#2563eb")
    tile(starts[1], "Expected Margin", margin_text, flag_colour)
    tile(starts[2], "Blowout Flag", str(blowout_flag), flag_colour)

    return _fig_to_svg(fig)


def render_pick_amplifier_bar(
    *,
    player_label: str,
    model_edge_pp: float,
    amplifier: float,
    effective_edge_pp: float,
) -> str:
    """Compact horizontal bar showing model → amplifier dial → effective edge."""
    fig, ax = plt.subplots(figsize=(6, 0.9))
    # 3 bars stacked: model, amplifier dial (scaled to 1.0 baseline), effective
    bars_y = [0]
    ax.barh(bars_y, [model_edge_pp], color=NEUTRAL_COLOUR, height=0.45, label=f"model {model_edge_pp:+.1f}pp")
    bar_colour = SURFACED_COLOUR if amplifier >= 1.0 else DOWNGRADED_COLOUR
    ax.barh(bars_y, [effective_edge_pp], color=bar_colour, height=0.45, alpha=0.65, label=f"effective {effective_edge_pp:+.1f}pp")

    ax.set_yticks([])
    ax.set_xlim(min(0, effective_edge_pp - 2), max(model_edge_pp, effective_edge_pp) + 5)
    ax.set_title(
        f"{player_label} — amplifier {amplifier:.2f}× → effective {effective_edge_pp:+.1f}pp",
        fontsize=9,
        loc="left",
    )
    ax.axvline(0, color="black", linewidth=0.6)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="lower right", fontsize=7, framealpha=0.9)
    return _fig_to_svg(fig)


def render_slate_hit_distribution(
    *,
    slate_name: str,
    hit_pmf: Mapping[int, float],
    combined_odds: float,
) -> str:
    """P(N legs hit) bar chart for the 8-leg slate."""
    n = max(hit_pmf.keys()) if hit_pmf else 8
    xs = list(range(n + 1))
    ys = [hit_pmf.get(k, 0.0) for k in xs]
    fig, ax = plt.subplots(figsize=(7, 2.2))
    bars = ax.bar(xs, ys, color=ATTACK_COLOUR, alpha=0.85)
    for x, y in zip(xs, ys):
        if y >= 0.01:
            ax.text(x, y + 0.005, f"{y*100:.1f}%", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(xs)
    ax.set_xlabel("Number of slate legs that hit (out of {n})".format(n=n))
    ax.set_ylabel("Probability")
    ax.set_ylim(0, max(0.4, max(ys) * 1.2))
    ax.set_title(
        f"{slate_name} slate — combined odds ${combined_odds:,.2f} — partial-hit distribution",
        fontsize=10,
        loc="left",
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    return _fig_to_svg(fig)


def render_team_attack_distribution(
    *,
    team_name: str,
    home_attack: Mapping[str, float],
    away_attack: Mapping[str, float] | None = None,
) -> str:
    """Side-by-side stacked bar of attack share (where each team scores from).

    If only one team's attack is provided, the chart shows that team alone.
    """
    edges = ["left", "middle", "right"]
    fig, ax = plt.subplots(figsize=(6, 2.2))
    x_labels = [team_name]
    values = [[home_attack.get(e, 0.0) * 100 for e in edges]]
    if away_attack is not None:
        x_labels.append("(opp)")
        values.append([away_attack.get(e, 0.0) * 100 for e in edges])

    arr = np.array(values)
    bottoms = np.zeros(len(x_labels))
    colours = [ATTACK_COLOUR, "#60a5fa", "#1e40af"]
    for i, (edge, colour) in enumerate(zip(edges, colours)):
        ax.bar(x_labels, arr[:, i], bottom=bottoms, color=colour, label=edge.upper())
        bottoms += arr[:, i]
    ax.set_ylabel("% tries scored")
    ax.set_ylim(0, 110)
    ax.legend(loc="upper right", fontsize=8, ncol=3)
    ax.set_title(f"Where {team_name} attacks", fontsize=10, loc="left")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    return _fig_to_svg(fig)
