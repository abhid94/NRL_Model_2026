"""Four round-wide 8-leg slates + partial-hit analytics.

A "slate" is exactly one player per match in the round (8 players for an
8-game round). The user combines slate legs into trixies, quads, etc., so
partial-hit profitability matters as much as the 8-fold win probability.

Slates produced:

* **CHALK** — lowest-odds back/FB per game with non-negative effective edge.
  Highest hit rate, lowest price; the "Slate A" of R10.
* **VALUE** — highest effective-edge player in the $2.40-$5.00 odds band.
  Mid-tier prices, the model's bread-and-butter.
* **MATCHUP_MAX** — highest effective-edge player REGARDLESS of position/
  odds. Direct expression of the matchup pack's signal — surfaces picks
  that the amplifier has bumped (or kept high).
* **SPINE_VARIANCE** — highest effective-edge FE/HB/SR/LK at odds >= $3.00.
  The variance slate — high reward, lower hit rate.

Partial-hit analytics use a Poisson-binomial over each leg's model_prob to
return ``P(>= N legs hit)`` for N ∈ {4, 5, 6, 7, 8}.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

import numpy as np
import pandas as pd

SLATE_NAMES: tuple[str, ...] = ("CHALK", "VALUE", "MATCHUP_MAX", "SPINE_VARIANCE")

VALUE_ODDS_MIN: float = 2.40
VALUE_ODDS_MAX: float = 5.00
SPINE_MIN_ODDS: float = 3.00
CHALK_ELIGIBLE_POSITIONS: frozenset[str] = frozenset({"WG", "FB", "CE"})
SPINE_ELIGIBLE_POSITIONS: frozenset[str] = frozenset({"FE", "HB", "SR", "LK"})


@dataclass
class SlateLeg:
    match_id: int
    player_id: int
    player_name: str
    squad_name: str
    position_code: str
    jersey_number: int
    odds: float
    bookmaker: str
    model_prob: float
    edge_pp: float
    amplifier: float
    effective_edge_pp: float


@dataclass
class Slate:
    name: str
    legs: list[SlateLeg] = field(default_factory=list)

    @property
    def combined_odds(self) -> float:
        if not self.legs:
            return 1.0
        x = 1.0
        for leg in self.legs:
            x *= leg.odds
        return x

    @property
    def avg_model_prob(self) -> float:
        if not self.legs:
            return 0.0
        return float(np.mean([leg.model_prob for leg in self.legs]))

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([leg.__dict__ for leg in self.legs])


def build_round_slates(
    predictions: pd.DataFrame,
    *,
    match_ids: list[int] | None = None,
) -> dict[str, Slate]:
    """Construct the 4 slates from an amplifier-attached predictions frame.

    Parameters
    ----------
    predictions : pd.DataFrame
        Must contain at minimum: ``match_id``, ``player_id``, ``player_name``,
        ``squad_name``, ``position_code``, ``jersey_number``, ``best_odds``,
        ``best_bookmaker``, ``model_prob``, ``model_edge_pp`` (or ``edge``),
        ``amplifier``, ``effective_edge_pp``.
    match_ids : list[int] | None
        Restrict to specific match_ids (the round's 8 matches). If None,
        use all unique match_ids present in ``predictions``.

    Returns
    -------
    dict[str, Slate]
        Keys are the slate names. Each slate has exactly 8 legs (one per
        match) when 8 matches are provided; missing matches yield NaN legs
        that are omitted (slate may have <8 if predictions are sparse).
    """
    if match_ids is None:
        match_ids = sorted(predictions["match_id"].unique().tolist())

    eligible = predictions.copy()
    # Drop rows missing odds — can't bet without a price.
    eligible = eligible[eligible["best_odds"].notna() & (eligible["best_odds"] > 1.0)]

    slates = {name: Slate(name=name) for name in SLATE_NAMES}

    for mid in match_ids:
        match_rows = eligible[eligible["match_id"] == mid]
        if match_rows.empty:
            continue

        slates["CHALK"].legs.append(
            _pick_chalk_leg(match_rows)
        ) if _pick_chalk_leg(match_rows) else None

        v = _pick_value_leg(match_rows)
        if v is not None:
            slates["VALUE"].legs.append(v)

        m = _pick_matchup_max_leg(match_rows)
        if m is not None:
            slates["MATCHUP_MAX"].legs.append(m)

        s = _pick_spine_variance_leg(match_rows)
        if s is not None:
            slates["SPINE_VARIANCE"].legs.append(s)

    # Filter trailing None entries that crept in via the `or None` syntax above.
    for slate in slates.values():
        slate.legs = [l for l in slate.legs if l is not None]

    return slates


def _row_to_leg(row: pd.Series) -> SlateLeg:
    return SlateLeg(
        match_id=int(row["match_id"]),
        player_id=int(row["player_id"]),
        player_name=str(row.get("player_name", "")),
        squad_name=str(row.get("squad_name", "")),
        position_code=str(row.get("position_code", "")),
        jersey_number=int(row["jersey_number"]) if pd.notna(row.get("jersey_number")) else -1,
        odds=float(row["best_odds"]),
        bookmaker=str(row.get("best_bookmaker", "")),
        model_prob=float(row.get("model_prob", 0.0)),
        edge_pp=float(row.get("model_edge_pp", row.get("edge", 0.0) * 100.0)),
        amplifier=float(row.get("amplifier", 1.0)),
        effective_edge_pp=float(row.get("effective_edge_pp", 0.0)),
    )


def _pick_chalk_leg(match_rows: pd.DataFrame) -> SlateLeg | None:
    pool = match_rows[
        match_rows["position_code"].isin(CHALK_ELIGIBLE_POSITIONS)
        & (match_rows["effective_edge_pp"] >= 0.0)
    ]
    if pool.empty:
        # Fall back: any back-line position regardless of edge.
        pool = match_rows[match_rows["position_code"].isin(CHALK_ELIGIBLE_POSITIONS)]
    if pool.empty:
        return None
    row = pool.sort_values("best_odds").iloc[0]
    return _row_to_leg(row)


def _pick_value_leg(match_rows: pd.DataFrame) -> SlateLeg | None:
    pool = match_rows[
        (match_rows["best_odds"] >= VALUE_ODDS_MIN)
        & (match_rows["best_odds"] <= VALUE_ODDS_MAX)
    ]
    if pool.empty:
        return None
    row = pool.sort_values("effective_edge_pp", ascending=False).iloc[0]
    return _row_to_leg(row)


def _pick_matchup_max_leg(match_rows: pd.DataFrame) -> SlateLeg | None:
    """Highest effective edge regardless of odds/position — the matchup-pack signature."""
    if match_rows.empty:
        return None
    row = match_rows.sort_values("effective_edge_pp", ascending=False).iloc[0]
    return _row_to_leg(row)


def _pick_spine_variance_leg(match_rows: pd.DataFrame) -> SlateLeg | None:
    pool = match_rows[
        match_rows["position_code"].isin(SPINE_ELIGIBLE_POSITIONS)
        & (match_rows["best_odds"] >= SPINE_MIN_ODDS)
    ]
    if pool.empty:
        return None
    row = pool.sort_values("effective_edge_pp", ascending=False).iloc[0]
    return _row_to_leg(row)


# ---------------------------------------------------------------------------
# Partial-hit analytics (Poisson-binomial)


def poisson_binomial_pmf(probs: list[float]) -> np.ndarray:
    """Return the PMF of the sum of independent Bernoullis with given probs.

    Result is a length-``n+1`` array where ``result[k]`` = P(exactly k hits).
    Computed by direct convolution — O(n^2) which is fine for n=8.
    """
    n = len(probs)
    pmf = np.zeros(n + 1)
    pmf[0] = 1.0
    for p in probs:
        new = np.zeros(n + 1)
        new[: n + 1] += pmf * (1.0 - p)
        new[1 : n + 1] += pmf[:n] * p
        pmf = new
    return pmf


def compute_slate_hit_distribution(slate: Slate) -> dict[int, float]:
    """``P(slate has exactly k legs hit)`` for k in 0..len(legs)."""
    if not slate.legs:
        return {}
    probs = [leg.model_prob for leg in slate.legs]
    pmf = poisson_binomial_pmf(probs)
    return {k: float(pmf[k]) for k in range(len(probs) + 1)}


def compute_partial_hit_probs(slate: Slate) -> dict[str, float]:
    """``P(>= N hits)`` for N ∈ {4, 5, 6, 7, 8}.

    Returns dict with keys ``ge_4``, ``ge_5``, ``ge_6``, ``ge_7``, ``ge_8``.
    """
    dist = compute_slate_hit_distribution(slate)
    if not dist:
        return {f"ge_{k}": 0.0 for k in (4, 5, 6, 7, 8)}
    out: dict[str, float] = {}
    for n in (4, 5, 6, 7, 8):
        out[f"ge_{n}"] = sum(p for k, p in dist.items() if k >= n)
    return out


def slate_summary_row(slate: Slate) -> dict:
    """Single-row summary suitable for display in the HTML brief header."""
    hits = compute_partial_hit_probs(slate)
    return {
        "slate": slate.name,
        "legs": len(slate.legs),
        "combined_odds": round(slate.combined_odds, 2),
        "avg_model_prob": round(slate.avg_model_prob, 3),
        **{k: round(v, 4) for k, v in hits.items()},
    }
