"""
world_cup_2026.py
-----------------
2026 FIFA World Cup group definitions and full tournament simulation.

Groups are from the official December 2025 draw (12 groups × 4 teams).
Simulation uses a Poisson xG model for score prediction and the classifier
to break ties in knockout matches.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import poisson

from data_preprocessing import GlobalAverages, build_live_feature_row

# ---------------------------------------------------------------------------
# Team name mapping  (WC display name → dataset name)
# ---------------------------------------------------------------------------
TEAM_NAME_MAP: dict[str, str] = {
    "Czechia": "Czech Republic",
    "USA": "United States",
    "Turkiye": "Turkey",
    "Ivory Coast": "Côte d'Ivoire",
    "Bosnia and Herzegovina": "Bosnia-Herzegovina",
    "Curacao": "Curaçao",
    "New Zealand": "New Zealand",
    "Cape Verde": "Cape Verde",
    "DR Congo": "DR Congo",
    "South Korea": "South Korea",
}

# ---------------------------------------------------------------------------
# Official 2026 FIFA World Cup groups (December 2025 draw)
# ---------------------------------------------------------------------------
GROUPS: dict[str, list[str]] = {
    "A": ["Mexico",      "South Africa",          "South Korea",  "Czechia"],
    "B": ["Canada",      "Bosnia and Herzegovina", "Qatar",        "Switzerland"],
    "C": ["Brazil",      "Morocco",               "Haiti",        "Scotland"],
    "D": ["USA",         "Paraguay",              "Australia",    "Turkiye"],
    "E": ["Germany",     "Curacao",               "Ivory Coast",  "Ecuador"],
    "F": ["Netherlands", "Japan",                 "Sweden",       "Tunisia"],
    "G": ["Belgium",     "Egypt",                 "Iran",         "New Zealand"],
    "H": ["Spain",       "Cape Verde",            "Saudi Arabia", "Uruguay"],
    "I": ["France",      "Senegal",               "Norway",       "Iraq"],
    "J": ["Argentina",   "Algeria",               "Austria",      "Jordan"],
    "K": ["Portugal",    "DR Congo",              "Uzbekistan",   "Colombia"],
    "L": ["England",     "Croatia",               "Ghana",        "Panama"],
}

_TOURNAMENT = "FIFA World Cup"
_NEUTRAL    = True
_HA         = 1.0  # all WC matches at neutral venues


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class MatchResult:
    home: str
    away: str
    home_score: int
    away_score: int
    home_xg: float
    away_xg: float

    @property
    def score_str(self) -> str:
        return f"{self.home_score} – {self.away_score}"

    @property
    def winner(self) -> str | None:
        if self.home_score > self.away_score:
            return self.home
        if self.away_score > self.home_score:
            return self.away
        return None  # draw


@dataclass
class TeamStanding:
    team: str
    group: str
    played: int = 0
    won: int = 0
    drawn: int = 0
    lost: int = 0
    gf: int = 0
    ga: int = 0
    points: int = 0

    @property
    def gd(self) -> int:
        return self.gf - self.ga

    def as_dict(self) -> dict:
        return {
            "Team": self.team,
            "P": self.played,
            "W": self.won,
            "D": self.drawn,
            "L": self.lost,
            "GF": self.gf,
            "GA": self.ga,
            "GD": self.gd,
            "Pts": self.points,
        }


# ---------------------------------------------------------------------------
# Core prediction helpers
# ---------------------------------------------------------------------------
def _ds(name: str) -> str:
    """Map WC display name to dataset name."""
    return TEAM_NAME_MAP.get(name, name)


def _poisson_score(
    home: str,
    away: str,
    globals_: GlobalAverages,
    *,
    home_advantage: float = _HA,
) -> tuple[int, int, float, float]:
    """Return (home_score, away_score, home_xg, away_xg) via Poisson model."""
    hs = globals_.stats_for(_ds(home))
    as_ = globals_.stats_for(_ds(away))
    avg = max(globals_.avg_goals_scored, 0.01)

    home_xg = float(np.clip(hs["goals_scored_avg"] * home_advantage
                            * as_["goals_conceded_avg"] / avg, 0.15, 6.0))
    away_xg = float(np.clip(as_["goals_scored_avg"]
                            * hs["goals_conceded_avg"] / avg, 0.15, 6.0))

    max_g = 9
    prob_matrix = np.outer(
        poisson.pmf(np.arange(max_g), home_xg),
        poisson.pmf(np.arange(max_g), away_xg),
    )
    h, a = np.unravel_index(np.argmax(prob_matrix), prob_matrix.shape)
    return int(h), int(a), home_xg, away_xg


def _win_probability(
    home: str,
    away: str,
    model: Any,
    encoder: Any,
    globals_: GlobalAverages,
) -> float:
    """Return P(home wins) from the classifier."""
    row = build_live_feature_row(
        home_team=_ds(home),
        away_team=_ds(away),
        globals_=globals_,
        h2h_goal_diff=0.0,
        tournament=_TOURNAMENT,
        is_neutral=_NEUTRAL,
        home_advantage=_HA,
    )
    proba = model.predict_proba(row)[0]
    classes = list(encoder.classes_)
    return float(proba[classes.index("Win")])


# ---------------------------------------------------------------------------
# Group stage
# ---------------------------------------------------------------------------
def _update_standing(
    standings: dict[str, TeamStanding],
    r: MatchResult,
) -> None:
    h, a = standings[r.home], standings[r.away]
    h.played += 1; a.played += 1
    h.gf += r.home_score; h.ga += r.away_score
    a.gf += r.away_score; a.ga += r.home_score
    if r.home_score > r.away_score:
        h.won += 1; a.lost += 1; h.points += 3
    elif r.away_score > r.home_score:
        a.won += 1; h.lost += 1; a.points += 3
    else:
        h.drawn += 1; a.drawn += 1; h.points += 1; a.points += 1


def simulate_group(
    group_name: str,
    teams: list[str],
    model: Any,
    encoder: Any,
    globals_: GlobalAverages,
) -> tuple[list[TeamStanding], list[MatchResult]]:
    standings = {t: TeamStanding(team=t, group=group_name) for t in teams}
    results: list[MatchResult] = []

    for home, away in itertools.combinations(teams, 2):
        hs, as_, hxg, axg = _poisson_score(home, away, globals_)
        r = MatchResult(home=home, away=away,
                        home_score=hs, away_score=as_,
                        home_xg=hxg, away_xg=axg)
        results.append(r)
        _update_standing(standings, r)

    sorted_standings = sorted(
        standings.values(),
        key=lambda s: (s.points, s.gd, s.gf),
        reverse=True,
    )
    return sorted_standings, results


def simulate_group_stage(
    model: Any,
    encoder: Any,
    globals_: GlobalAverages,
) -> dict[str, Any]:
    all_standings: dict[str, list[TeamStanding]] = {}
    all_matches:   dict[str, list[MatchResult]]   = {}

    for group, teams in GROUPS.items():
        standings, matches = simulate_group(group, teams, model, encoder, globals_)
        all_standings[group] = standings
        all_matches[group]   = matches

    first_place  = [all_standings[g][0] for g in GROUPS]
    second_place = [all_standings[g][1] for g in GROUPS]
    third_place  = [all_standings[g][2] for g in GROUPS]

    best_thirds = sorted(
        third_place,
        key=lambda s: (s.points, s.gd, s.gf),
        reverse=True,
    )[:8]

    return {
        "standings": all_standings,
        "matches":   all_matches,
        "first":     first_place,
        "second":    second_place,
        "third":     third_place,
        "best_thirds": best_thirds,
    }


# ---------------------------------------------------------------------------
# Knockout simulation
# ---------------------------------------------------------------------------
def _knockout_match(
    home: str,
    away: str,
    model: Any,
    encoder: Any,
    globals_: GlobalAverages,
) -> MatchResult:
    """Predict a knockout match; resolve draws via classifier win probability."""
    hs, as_, hxg, axg = _poisson_score(home, away, globals_)
    if hs == as_:
        win_p = _win_probability(home, away, model, encoder, globals_)
        if win_p >= 0.5:
            hs += 1
        else:
            as_ += 1
    return MatchResult(home=home, away=away,
                       home_score=hs, away_score=as_,
                       home_xg=hxg, away_xg=axg)


def _simulate_round(
    pairs: list[tuple[str, str]],
    model: Any,
    encoder: Any,
    globals_: GlobalAverages,
) -> tuple[list[str], list[MatchResult]]:
    winners, results = [], []
    for home, away in pairs:
        r = _knockout_match(home, away, model, encoder, globals_)
        results.append(r)
        winners.append(r.home if r.home_score > r.away_score else r.away)
    return winners, results


# ---------------------------------------------------------------------------
# Build Round-of-32 bracket
# ---------------------------------------------------------------------------
def _build_r32_bracket(gs: dict[str, Any]) -> list[tuple[str, str]]:
    """
    Seed the 32 qualified teams and pair them:
      seeds  1-12 = group winners  (ordered A→L)
      seeds 13-24 = runners-up     (ordered A→L)
      seeds 25-32 = 8 best thirds  (best → worst)

    Pairing: seed k faces seed (33-k) — classic single-elimination bracket.
    """
    seeds: list[str] = (
        [s.team for s in gs["first"]]
        + [s.team for s in gs["second"]]
        + [s.team for s in gs["best_thirds"]]
    )
    # seeds is length 32
    pairs = [(seeds[i], seeds[31 - i]) for i in range(16)]
    return pairs


# ---------------------------------------------------------------------------
# Full tournament
# ---------------------------------------------------------------------------
def simulate_tournament(
    model: Any,
    encoder: Any,
    globals_: GlobalAverages,
) -> dict[str, Any]:
    """
    Simulate all stages from group phase to the final.
    Returns a dict with 'group_stage', 'knockout' (per round), and 'champion'.
    """
    gs = simulate_group_stage(model, encoder, globals_)
    r32_pairs = _build_r32_bracket(gs)

    knockout: dict[str, dict] = {}
    round_names = [
        "Round of 32", "Round of 16",
        "Quarterfinals", "Semifinals", "Final",
    ]
    current_pairs = r32_pairs

    for rname in round_names:
        winners, results = _simulate_round(current_pairs, model, encoder, globals_)
        knockout[rname] = {"pairs": current_pairs, "results": results, "winners": winners}
        if len(winners) == 1:
            break
        current_pairs = [(winners[i], winners[i + 1]) for i in range(0, len(winners) - 1, 2)]

    champion = knockout.get("Final", {}).get("winners", [None])[0]

    # Third-place match between SF losers
    if "Semifinals" in knockout:
        sf_results = knockout["Semifinals"]["results"]
        losers = []
        for r in sf_results:
            loser = r.away if r.home_score > r.away_score else r.home
            losers.append(loser)
        if len(losers) == 2:
            tp_result = _knockout_match(losers[0], losers[1], model, encoder, globals_)
            knockout["Third Place"] = {
                "pairs": [(losers[0], losers[1])],
                "results": [tp_result],
                "winners": [tp_result.home if tp_result.home_score > tp_result.away_score
                            else tp_result.away],
            }

    return {"group_stage": gs, "knockout": knockout, "champion": champion}
