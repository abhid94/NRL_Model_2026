"""Project configuration and constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "nrl_data.db"
FEATURE_STORE_DIR = DATA_DIR / "feature_store"
MODEL_ARTIFACTS_DIR = DATA_DIR / "model_artifacts"
BACKTEST_RESULTS_DIR = DATA_DIR / "backtest_results"

DEFAULT_PLAYER_FEATURE_WINDOWS = (3, 5, 10)
DEFAULT_TEAM_FEATURE_WINDOWS = (3, 5, 10)

# Edge mappings for try scoring analysis
# Based on validated team edge attack patterns (see docs/plans/ats_strategy.md)
# NRL convention: jersey 2 = Right Wing, 3 = Right Centre, 4 = Left Centre, 5 = Left Wing
JERSEY_TO_EDGE: Mapping[int, str] = {
    2: "right",  # Right Wing
    3: "right",  # Right Centre
    11: "left",  # Left Second Row
    4: "left",  # Left Centre
    5: "left",  # Left Wing
    12: "right",  # Right Second Row
    8: "middle",  # Prop
    9: "middle",  # Hooker
    10: "middle",  # Prop
    13: "middle",  # Lock
}

# Confidence that the static jersey-to-edge mapping reflects actual deployment.
# Wings: very reliable (rarely swap). Centres: mostly reliable.
# Second rowers: frequently swapped between edges by coaches.
JERSEY_EDGE_CONFIDENCE: Mapping[int, float] = {
    2: 0.90,   # Right Wing — very reliable
    3: 0.85,   # Right Centre — mostly reliable
    4: 0.85,   # Left Centre — mostly reliable
    5: 0.90,   # Left Wing — very reliable
    11: 0.60,  # Left Second Row — often swapped
    12: 0.60,  # Right Second Row — often swapped
    8: 0.95,   # Prop — always middle
    9: 0.95,   # Prop — always middle
    10: 0.95,  # Prop — always middle
    13: 0.95,  # Lock — always middle
}


@dataclass(frozen=True)
class PositionInfo:
    """Metadata about a jersey position."""

    code: str
    label: str


JERSEY_NUMBER_POSITION: Mapping[int, PositionInfo] = {
    1: PositionInfo("FB", "Fullback"),
    2: PositionInfo("WG", "Wing"),
    3: PositionInfo("CE", "Centre"),
    4: PositionInfo("CE", "Centre"),
    5: PositionInfo("WG", "Wing"),
    6: PositionInfo("FE", "Five-eighth"),
    7: PositionInfo("HB", "Halfback"),
    8: PositionInfo("PR", "Prop"),
    9: PositionInfo("HK", "Hooker"),
    10: PositionInfo("PR", "Prop"),
    11: PositionInfo("SR", "Second Row"),
    12: PositionInfo("SR", "Second Row"),
    13: PositionInfo("LK", "Lock"),
    14: PositionInfo("INT", "Interchange"),
    15: PositionInfo("INT", "Interchange"),
    16: PositionInfo("INT", "Interchange"),
    17: PositionInfo("INT", "Interchange"),
}

DEFAULT_RESERVE_POSITION = PositionInfo("RES", "Reserve")

# ---------------------------------------------------------------------------
# Robust position-label → code normalization.
#
# Scraped/realized position labels vary by source: nrl.com emits "Five-Eighth"
# and "Second Row", player_stats_{year} uses "Five-Eighth"/"Interchange", and the
# canonical JERSEY_NUMBER_POSITION labels use "Five-eighth". A fragile
# {label: code} map silently drops the variants and falls back to the jersey
# guess — which is exactly the position bug seen in the HTML deliverables.
# `position_code_from_label` normalizes (lowercase, strip punctuation) and maps
# every known synonym to a code.
# ---------------------------------------------------------------------------
POSITION_LABEL_TO_CODE: dict[str, str] = {
    # Fullback
    "fullback": "FB", "full back": "FB", "fb": "FB",
    # Wing
    "wing": "WG", "winger": "WG", "left wing": "WG", "right wing": "WG", "wg": "WG",
    # Centre
    "centre": "CE", "center": "CE", "left centre": "CE", "right centre": "CE", "ce": "CE",
    # Five-eighth
    "five eighth": "FE", "fiveeighth": "FE", "five-eighth": "FE", "pivot": "FE",
    "stand off": "FE", "standoff": "FE", "5 8": "FE", "fe": "FE",
    # Halfback
    "halfback": "HB", "half back": "HB", "half": "HB", "scrum half": "HB", "hb": "HB",
    # Prop / front row
    "prop": "PR", "front row": "PR", "front rower": "PR", "pr": "PR",
    # Hooker / dummy half
    "hooker": "HK", "dummy half": "HK", "rake": "HK", "hk": "HK",
    # Second row / edge back-row
    "second row": "SR", "second rower": "SR", "2nd row": "SR", "back row": "SR",
    "back rower": "SR", "backrow": "SR", "edge": "SR", "sr": "SR",
    # Lock
    "lock": "LK", "lock forward": "LK", "loose forward": "LK", "lk": "LK",
    # Interchange / bench
    "interchange": "INT", "bench": "INT", "int": "INT",
    # Reserve
    "reserve": "RES", "reserves": "RES", "res": "RES",
}


def normalize_position_label(label: str | None) -> str:
    """Lowercase, strip accents/punctuation, and collapse whitespace for lookup."""
    if not label:
        return ""
    s = str(label).strip().lower()
    # Replace hyphens, slashes, dots with spaces; drop other punctuation
    for ch in ("-", "/", ".", "_"):
        s = s.replace(ch, " ")
    return " ".join(s.split())


def position_code_from_label(label: str | None) -> str | None:
    """Map a free-text position label (any source) to a canonical code.

    Returns None if the label is empty or unrecognized (caller decides the
    fallback — typically the jersey-based guess).
    """
    norm = normalize_position_label(label)
    if not norm:
        return None
    return POSITION_LABEL_TO_CODE.get(norm)

# ---------------------------------------------------------------------------
# Staking & Risk Parameters (CLAUDE.md Section 11)
# ---------------------------------------------------------------------------
DEFAULT_INITIAL_BANKROLL: float = 10_000.0
DEFAULT_KELLY_FRACTION: float = 0.25
MAX_STAKE_PCT: float = 0.05
MAX_ROUND_EXPOSURE_PCT: float = 0.20
MAX_BETS_PER_ROUND: int = 15
MAX_BETS_PER_MATCH: int = 4
MIN_STAKE: float = 5.0
MIN_EDGE_THRESHOLD: float = 0.07  # Raised from 0.05 — backtest-optimized for ensemble model

# Position eligibility for ATS betting
# Only bet: backs + halves + back-rowers. Never bet: props, hookers, interchange, reserves.
ELIGIBLE_POSITION_CODES: frozenset[str] = frozenset({
    "FB", "WG", "CE", "FE", "HB", "SR", "LK",
})


# ---------------------------------------------------------------------------
# Team name aliases for scraping (maps scraped short names → canonical squad_name)
# Used by src/ingestion/ingest_team_lists._build_team_lookup()
# ---------------------------------------------------------------------------
TEAM_NICKNAME_OVERRIDES: dict[str, str] = {
    # LeagueUnlimited commonly uses these short forms
    "Knights": "Newcastle Knights",
    "Cowboys": "North Queensland Cowboys",
    "Bulldogs": "Canterbury-Bankstown Bulldogs",
    "Dragons": "St George-Illawarra Dragons",
    "Roosters": "Sydney Roosters",
    "Broncos": "Brisbane Broncos",
    "Raiders": "Canberra Raiders",
    "Storm": "Melbourne Storm",
    "Eels": "Parramatta Eels",
    "Panthers": "Penrith Panthers",
    "Sharks": "Cronulla-Sutherland Sharks",
    "Wests Tigers": "Wests Tigers",
    "Tigers": "Wests Tigers",
    "Rabbitohs": "South Sydney Rabbitohs",
    "Sea Eagles": "Manly-Warringah Sea Eagles",
    "Titans": "Gold Coast Titans",
    "Warriors": "Warriors",
    "Dolphins": "Dolphins",
    # The Odds API uses slightly different names (no hyphens)
    "Canterbury Bulldogs": "Canterbury-Bankstown Bulldogs",
    "St George Illawarra Dragons": "St George-Illawarra Dragons",
    "New Zealand Warriors": "Warriors",
    "Cronulla Sutherland Sharks": "Cronulla-Sutherland Sharks",
    "Manly Warringah Sea Eagles": "Manly-Warringah Sea Eagles",
    # odds-api.io uses slightly different names
    "Dolphins (Nrl)": "Dolphins",
    "Manly Sea Eagles": "Manly-Warringah Sea Eagles",
    "Cronulla-Sutherland Sharks": "Cronulla-Sutherland Sharks",
}


# ---------------------------------------------------------------------------
# Odds API Configuration (The Odds API — https://the-odds-api.com)
# ---------------------------------------------------------------------------
ODDS_API_SPORT_KEY: str = "rugbyleague_nrl"
ODDS_API_MARKET: str = "player_try_scorer_anytime"
ODDS_API_REGIONS: str = "au"
ODDS_API_BOOKMAKERS: tuple[str, ...] = (
    "sportsbet", "tab", "ladbrokes_au", "pointsbetau", "betr_au",
    "tabtouch", "unibet", "betright",
)
BOOKMAKER_DISPLAY_NAMES: dict[str, str] = {
    "sportsbet": "Sportsbet",
    "tab": "TAB",
    "ladbrokes_au": "Ladbrokes",
    "pointsbetau": "Pointsbet",
    "betr_au": "Betr",
    "tabtouch": "TABtouch",
    "unibet": "Unibet",
    "betright": "BetRight",
}
# Margin correction: bookmaker implied probs are ~12-18% inflated vs Betfair's 4-8%
# Multiply bookmaker implied_prob by this factor to approximate Betfair scale.
BOOKMAKER_MARGIN_CORRECTION: float = 0.84

# Per-bookmaker margin corrections — blended (70% prior 0.88 + 30% 2026 actual, 3 rounds).
# Values represent 1/overround — multiply implied_prob by this to get fair prob.
# 2026 actual: all bookmakers overpricing ATS (avg implied 24-30% vs actual 18-21%).
# Will be refined as more 2026 rounds accumulate; updated at runtime by
# compute_bookmaker_margins() from actual odds data.
BOOKMAKER_MARGIN_CORRECTIONS: dict[str, float] = {
    "sportsbet": 0.857,
    "tab": 0.798,
    "ladbrokes_au": 0.861,
    "pointsbetau": 0.846,
    "betr_au": 0.849,
    "tabtouch": 0.825,
    "unibet": 0.825,
    "betright": 0.840,
    "bet365": 0.880,
}

# ---------------------------------------------------------------------------
# Odds-API.io Configuration (https://odds-api.io — Bet365 odds source)
# Free tier: 2 bookmakers, 100 requests/hour
# ---------------------------------------------------------------------------
ODDS_API_IO_BASE_URL: str = "https://api.odds-api.io/v3"
ODDS_API_IO_SPORT: str = "rugby"
ODDS_API_IO_BOOKMAKERS: tuple[str, ...] = ("Bet365",)  # Case-sensitive on this API
ODDS_API_IO_REQUEST_TIMEOUT: int = 10
BOOKMAKER_DISPLAY_NAMES_IO: dict[str, str] = {
    "bet365": "Bet365",
}

# ---------------------------------------------------------------------------
# Champion Data API Configuration
# ---------------------------------------------------------------------------
CHAMPION_DATA_COMP_IDS: dict[int, int] = {2024: 12445, 2025: 12755, 2026: 12999}
CHAMPION_DATA_BASE_URL: str = "https://mc.championdata.com/data"

# Edge side mappings for jersey → attacking side (used in ingestion)
# NRL convention: jersey 2 = Right Wing, 3 = Right Centre, 4 = Left Centre, 5 = Left Wing
JERSEY_TO_SIDE: dict[int, str] = {
    4: "Left",
    5: "Left",
    11: "Left",
    2: "Right",
    3: "Right",
    12: "Right",
}
JERSEY_DEFAULT_SIDE: str = "Middle"

# ---------------------------------------------------------------------------
# Position Try Rate Priors (from 2024-2025 data — CLAUDE.md Section 3.3 Note 7)
# Used for Bayesian shrinkage of player try rates.
# ---------------------------------------------------------------------------
POSITION_TRY_RATES: dict[str, float] = {
    "WG": 0.478,   # Wing
    "FB": 0.375,   # Fullback
    "CE": 0.278,   # Centre
    "FE": 0.200,   # Five-eighth
    "HB": 0.160,   # Halfback
    "SR": 0.140,   # Second Row
    "LK": 0.120,   # Lock
    "HK": 0.100,   # Hooker
    "PR": 0.086,   # Prop
    "INT": 0.056,  # Interchange
    "RES": 0.040,  # Reserve
}

# Bayesian shrinkage strength parameter (k in the prior weighting formula)
BAYESIAN_SHRINKAGE_K: int = 10

# EWM (exponential weighted moving average) span for form features
EWM_SPAN: int = 5

# ---------------------------------------------------------------------------
# CLV Tracking & Adaptive Kelly Configuration
# ---------------------------------------------------------------------------
CLV_TABLE_NAME: str = "clv_tracking"
CLV_NEGATIVE_ROUNDS_THRESHOLD: int = 3  # Reduce Kelly if negative CLV for N+ rounds
CLV_NEGATIVE_MULTIPLIER: float = 0.6     # Kelly multiplier when CLV trend is negative
EARLY_SEASON_ROUNDS: int = 4             # Rounds considered "early season"
EARLY_SEASON_KELLY_MULTIPLIER: float = 0.5  # Kelly multiplier for early-season

# Bookmaker rotation: max bets before preferring alternative
BOOKMAKER_ROTATION_MAX_BETS: int = 20    # Max bets at one bookmaker in last 5 rounds
BOOKMAKER_ROTATION_WINDOW: int = 5       # Rounds to look back for rotation
BOOKMAKER_ROTATION_MAX_ODDS_GAP: float = 0.05  # Max odds gap (%) to switch bookmaker


def position_from_jersey(jersey_number: int | None) -> PositionInfo:
    """Infer position metadata from a jersey number.

    Parameters
    ----------
    jersey_number : int | None
        Jersey number for a player appearance.

    Returns
    -------
    PositionInfo
        Position metadata inferred from the jersey number.
    """
    if jersey_number is None:
        return DEFAULT_RESERVE_POSITION
    return JERSEY_NUMBER_POSITION.get(jersey_number, DEFAULT_RESERVE_POSITION)
