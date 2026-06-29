"""
data_preprocessing.py
---------------------
Feature engineering for FIFA match-outcome prediction.

Exposes :func:`build_feature_matrix` which takes the two raw Kaggle-style
CSVs and returns a leak-free, time-ordered feature matrix ready for
modelling, plus a :class:`GlobalAverages` object used by the live Streamlit
inference path to impute missing team data.

Features produced per match
---------------------------
* home/away rolling goals scored & conceded (last 10 matches, shifted)
* home/away win-rate over last 10 matches
* home/away current FIFA ranking + points (as-of match date)
* head-to-head goal differential (all prior meetings)
* rest-days since last fixture
* neutral-venue flag, tournament-importance weight
* rank differential and points differential

All rolling computations use ``groupby().shift(1)`` before rolling so a match
never contributes to its own features (strict no-leakage). Rankings are joined
with ``merge_asof(direction='backward')`` — each match sees only snapshots
strictly before the match date.
"""
from __future__ import annotations

from squad_features import build_country_strength_lookup, merge_squad_features
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROLLING_WINDOW: int = 10

TOURNAMENT_IMPORTANCE: dict[str, float] = {
    "Friendly": 1.0,
    "FIFA World Cup qualification": 2.5,
    "UEFA Euro qualification": 2.2,
    "UEFA Nations League": 2.0,
    "AFCON qualification": 2.0,
    "Copa America": 3.0,
    "FIFA World Cup": 4.0,
    "UEFA Euro": 3.5,
    "Gold Cup": 2.5,
    "Asian Cup": 2.5,
}

MODEL_FEATURE_COLS: list[str] = [
    "home_goals_scored_avg", "home_goals_conceded_avg", "home_win_rate",
    "home_rest_days", "home_rank", "home_total_points",
    "away_goals_scored_avg", "away_goals_conceded_avg", "away_win_rate",
    "away_rest_days", "away_rank", "away_total_points",
    "rank_diff", "points_diff", "h2h_goal_diff",
    "tournament_importance", "is_neutral",
    # Squad strength features (from EA FC ratings)
    "home_squad_avg_rating", "away_squad_avg_rating",
    "home_squad_top11_rating", "away_squad_top11_rating",
    "home_squad_attack_rating", "away_squad_attack_rating",
    "home_squad_midfield_rating", "away_squad_midfield_rating",
    "home_squad_defense_rating", "away_squad_defense_rating",
    "home_squad_gk_rating", "away_squad_gk_rating",
    "home_squad_depth", "away_squad_depth",
]


@dataclass
class GlobalAverages:
    """Fallback statistics used when a team has no historical data."""
    avg_goals_scored: float = 1.3
    avg_goals_conceded: float = 1.3
    avg_win_rate: float = 0.33
    avg_rank: float = 100.0
    avg_points: float = 1200.0
    # Squad-feature global averages
    avg_squad_avg_rating: float = 70.0
    avg_squad_top11_rating: float = 72.0
    avg_squad_attack_rating: float = 70.0
    avg_squad_midfield_rating: float = 70.0
    avg_squad_defense_rating: float = 70.0
    avg_squad_gk_rating: float = 72.0
    avg_squad_depth: float = 20.0

    team_latest_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    team_squad_stats: dict[str, dict[str, float]] = field(default_factory=dict)

    def stats_for(self, team: str) -> dict[str, float]:
        """Return most-recent rolling/ranking stats for ``team``, with global fallback."""
        if team in self.team_latest_stats:
            return self.team_latest_stats[team]
        return {
            "goals_scored_avg": self.avg_goals_scored,
            "goals_conceded_avg": self.avg_goals_conceded,
            "win_rate": self.avg_win_rate,
            "rank": self.avg_rank,
            "points": self.avg_points,
        }

    def squad_for(self, team: str) -> dict[str, float]:
        """Return squad stats for ``team``, with global fallback for unknown teams."""
        if team in self.team_squad_stats:
            return self.team_squad_stats[team]
        return {
            "squad_avg_rating": self.avg_squad_avg_rating,
            "squad_top11_rating": self.avg_squad_top11_rating,
            "squad_attack_rating": self.avg_squad_attack_rating,
            "squad_midfield_rating": self.avg_squad_midfield_rating,
            "squad_defense_rating": self.avg_squad_defense_rating,
            "squad_gk_rating": self.avg_squad_gk_rating,
            "squad_depth": self.avg_squad_depth,
        }


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
def load_raw(
    results_path: Path,
    rankings_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load both raw CSVs, perform minimal cleaning, and sort chronologically."""
    results = pd.read_csv(results_path, parse_dates=["date"])
    rankings = pd.read_csv(rankings_path, parse_dates=["rank_date"])

    for col in ("home_team", "away_team", "tournament", "city", "country"):
        if col in results.columns:
            results[col] = results[col].astype(str).str.strip()

    results = (
        results.dropna(subset=["home_team", "away_team",
                               "home_score", "away_score", "date"])
        .astype({"home_score": int, "away_score": int})
        .sort_values("date")
        .reset_index(drop=True)
    )
    # Stable unique match id — survives all downstream merges.
    results["match_id"] = results.index.astype(int)

    rankings["country_full"] = rankings["country_full"].astype(str).str.strip()
    rankings = rankings.sort_values("rank_date").reset_index(drop=True)

    return results, rankings


# ---------------------------------------------------------------------------
# Target label
# ---------------------------------------------------------------------------
def _label_outcome(home_score: int, away_score: int) -> str:
    """Return 'Win' / 'Loss' / 'Draw' from the **home team's** perspective."""
    if home_score > away_score:
        return "Win"
    if home_score < away_score:
        return "Loss"
    return "Draw"


# ---------------------------------------------------------------------------
# Long-format team-match frame (each match -> 2 rows, one per team)
# ---------------------------------------------------------------------------
def _to_long_format(results: pd.DataFrame) -> pd.DataFrame:
    """Explode each match into two team-perspective rows."""
    home = results.rename(columns={
        "home_team": "team",
        "away_team": "opponent",
        "home_score": "goals_scored",
        "away_score": "goals_conceded",
    }).copy()
    home["is_home"] = 1

    away = results.rename(columns={
        "away_team": "team",
        "home_team": "opponent",
        "away_score": "goals_scored",
        "home_score": "goals_conceded",
    }).copy()
    away["is_home"] = 0

    long_df = (
        pd.concat([home, away], ignore_index=True)
        .sort_values(["team", "date"])
        .reset_index(drop=True)
    )
    long_df["won"] = (long_df["goals_scored"] > long_df["goals_conceded"]).astype(int)
    return long_df


# ---------------------------------------------------------------------------
# Rolling features per team (strict no-leakage via shift(1))
# ---------------------------------------------------------------------------
def _compute_rolling_features(
    long_df: pd.DataFrame,
    window: int = ROLLING_WINDOW,
) -> pd.DataFrame:
    """Rolling mean goals scored/conceded/win-rate + rest days, shifted by 1."""
    grp = long_df.groupby("team", group_keys=False)

    long_df["goals_scored_avg"] = grp["goals_scored"].apply(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean()
    )
    long_df["goals_conceded_avg"] = grp["goals_conceded"].apply(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean()
    )
    long_df["win_rate"] = grp["won"].apply(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean()
    )
    long_df["rest_days"] = grp["date"].apply(lambda s: s.diff().dt.days)
    return long_df


# ---------------------------------------------------------------------------
# As-of rankings merge
# ---------------------------------------------------------------------------
def _attach_rankings(long_df: pd.DataFrame, rankings: pd.DataFrame) -> pd.DataFrame:
    """Attach the most-recent ranking snapshot strictly before the match date."""
    rk = (
        rankings[["rank_date", "country_full", "rank", "total_points"]]
        .rename(columns={"country_full": "team", "rank_date": "date"})
        .sort_values("date")
    )
    long_df = long_df.sort_values("date")
    return pd.merge_asof(long_df, rk, on="date", by="team", direction="backward")


# ---------------------------------------------------------------------------
# Head-to-head cumulative goal differential (leak-free)
# ---------------------------------------------------------------------------
def _h2h_goal_diff(results: pd.DataFrame) -> pd.Series:
    """Cumulative goal-diff in prior meetings (home-team perspective)."""
    r = results.copy()
    r["pair_key"] = r.apply(
        lambda row: tuple(sorted([row["home_team"], row["away_team"]])),
        axis=1,
    )
    r["first_team"] = r["pair_key"].str[0]
    signed = np.where(
        r["home_team"] == r["first_team"],
        r["home_score"] - r["away_score"],
        r["away_score"] - r["home_score"],
    )
    r["signed_gd_first"] = signed
    r["cum_gd_first"] = (
        r.groupby("pair_key")["signed_gd_first"]
        .apply(lambda s: s.shift(1).cumsum().fillna(0))
        .reset_index(level=0, drop=True)
    )
    home_gd = np.where(
        r["home_team"] == r["first_team"],
        r["cum_gd_first"],
        -r["cum_gd_first"],
    )
    return pd.Series(home_gd, index=r.index, name="h2h_goal_diff")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def build_feature_matrix(
    results_path: Path,
    rankings_path: Path,
) -> tuple[pd.DataFrame, GlobalAverages]:
    """
    End-to-end feature engineering pipeline.

    Returns
    -------
    features : DataFrame with date, home_team, away_team, numeric features
               and 'outcome' target.
    globals_ : GlobalAverages object for live imputation of unseen teams.
    """
    

    results, rankings = load_raw(results_path, rankings_path)

    long_df = _to_long_format(results)
    long_df = _compute_rolling_features(long_df)
    long_df = _attach_rankings(long_df, rankings)

    feat_cols = ["goals_scored_avg", "goals_conceded_avg", "win_rate",
                 "rest_days", "rank", "total_points"]

    home_feats = long_df[long_df["is_home"] == 1][
        ["match_id"] + feat_cols
    ].rename(columns={c: f"home_{c}" for c in feat_cols})

    away_feats = long_df[long_df["is_home"] == 0][
        ["match_id"] + feat_cols
    ].rename(columns={c: f"away_{c}" for c in feat_cols})

    base = results[["match_id", "date", "home_team", "away_team",
                    "home_score", "away_score", "tournament", "neutral"]]
    merged = base.merge(home_feats, on="match_id", how="left") \
                 .merge(away_feats, on="match_id", how="left")

    # Head-to-head goal diff — keyed on match_id order (results is the source).
    merged["h2h_goal_diff"] = _h2h_goal_diff(results).values

    merged["rank_diff"] = merged["away_rank"] - merged["home_rank"]
    merged["points_diff"] = merged["home_total_points"] - merged["away_total_points"]
    merged["tournament_importance"] = (
        merged["tournament"].map(TOURNAMENT_IMPORTANCE).fillna(1.0)
    )
    merged["is_neutral"] = merged["neutral"].astype(int)

    # Layer on squad strength from EA FC ratings (per-country features).
    country_strength = build_country_strength_lookup()
    merged = merge_squad_features(merged, country_strength)

    merged["outcome"] = [
        _label_outcome(h, a)
        for h, a in zip(merged["home_score"], merged["away_score"])
    ]

    # Drop rows with no rolling history at all (very first match per team).
    merged = merged.dropna(subset=["home_goals_scored_avg", "away_goals_scored_avg"])

    # ---- Global averages & per-team latest stats for live inference -------
    globals_ = GlobalAverages(
        avg_goals_scored=float(
            merged[["home_goals_scored_avg", "away_goals_scored_avg"]].mean().mean()
        ),
        avg_goals_conceded=float(
            merged[["home_goals_conceded_avg", "away_goals_conceded_avg"]].mean().mean()
        ),
        avg_win_rate=float(
            merged[["home_win_rate", "away_win_rate"]].mean().mean()
        ),
        avg_rank=float(merged[["home_rank", "away_rank"]].mean().mean()),
        avg_points=float(
            merged[["home_total_points", "away_total_points"]].mean().mean()
        ),
    )
    # ---- Squad strength averages & per-team lookup -----------------------
    squad_cols = [
        "squad_avg_rating", "squad_top11_rating",
        "squad_attack_rating", "squad_midfield_rating",
        "squad_defense_rating", "squad_gk_rating", "squad_depth",
    ]
    for col in squad_cols:
        home_col, away_col = f"home_{col}", f"away_{col}"
        if home_col in merged.columns and away_col in merged.columns:
            setattr(
                globals_,
                f"avg_{col}",
                float(merged[[home_col, away_col]].mean().mean()),
            )

    # Per-country squad stats — re-fetch the country lookup and store as dict.
    country_strength = build_country_strength_lookup()
    globals_.team_squad_stats = {
        row["country"]: {col: float(row[col]) for col in squad_cols if col in row}
        for _, row in country_strength.iterrows()
    }
    latest = (
        long_df.sort_values("date").groupby("team").tail(1)
        .set_index("team")[feat_cols]
    )
    globals_.team_latest_stats = {
        team: {
            "goals_scored_avg":
                float(row["goals_scored_avg"]) if pd.notna(row["goals_scored_avg"])
                else globals_.avg_goals_scored,
            "goals_conceded_avg":
                float(row["goals_conceded_avg"]) if pd.notna(row["goals_conceded_avg"])
                else globals_.avg_goals_conceded,
            "win_rate":
                float(row["win_rate"]) if pd.notna(row["win_rate"])
                else globals_.avg_win_rate,
            "rank":
                float(row["rank"]) if pd.notna(row["rank"])
                else globals_.avg_rank,
            "points":
                float(row["total_points"]) if pd.notna(row["total_points"])
                else globals_.avg_points,
        }
        for team, row in latest.iterrows()
    }

    features = (
        merged[["date", "home_team", "away_team"] + MODEL_FEATURE_COLS + ["outcome"]]
        .sort_values("date")
        .reset_index(drop=True)
        .fillna({
            "home_rest_days": 7.0, "away_rest_days": 7.0,
            "home_rank": globals_.avg_rank, "away_rank": globals_.avg_rank,
            "home_total_points": globals_.avg_points,
            "away_total_points": globals_.avg_points,
            "h2h_goal_diff": 0.0,
        })
    )
    return features, globals_


def build_live_feature_row(
    home_team: str,
    away_team: str,
    globals_: GlobalAverages,
    h2h_goal_diff: float = 0.0,
    tournament: str = "Friendly",
    is_neutral: bool = False,
    home_advantage: float = 1.0,
) -> pd.DataFrame:
    """
    Build a single-row feature frame for live inference.

    Unseen teams fall back to :class:`GlobalAverages` means. The
    ``home_advantage`` multiplier (0–2) is applied to the home side's
    rolling goals-scored and win-rate.
    """
    hs = globals_.stats_for(home_team)
    as_ = globals_.stats_for(away_team)
    hsq = globals_.squad_for(home_team)
    asq = globals_.squad_for(away_team)

    row = {
        # Core rolling / ranking features
        "home_goals_scored_avg":   hs["goals_scored_avg"] * home_advantage,
        "home_goals_conceded_avg": hs["goals_conceded_avg"],
        "home_win_rate":           min(hs["win_rate"] * home_advantage, 1.0),
        "home_rest_days":          7.0,
        "home_rank":               hs["rank"],
        "home_total_points":       hs["points"],
        "away_goals_scored_avg":   as_["goals_scored_avg"],
        "away_goals_conceded_avg": as_["goals_conceded_avg"],
        "away_win_rate":           as_["win_rate"],
        "away_rest_days":          7.0,
        "away_rank":               as_["rank"],
        "away_total_points":       as_["points"],
        "rank_diff":               as_["rank"] - hs["rank"],
        "points_diff":             hs["points"] - as_["points"],
        "h2h_goal_diff":           h2h_goal_diff,
        "tournament_importance":   TOURNAMENT_IMPORTANCE.get(tournament, 1.0),
        "is_neutral":              int(is_neutral),
        # Squad strength features
        "home_squad_avg_rating":      hsq["squad_avg_rating"],
        "away_squad_avg_rating":      asq["squad_avg_rating"],
        "home_squad_top11_rating":    hsq["squad_top11_rating"],
        "away_squad_top11_rating":    asq["squad_top11_rating"],
        "home_squad_attack_rating":   hsq["squad_attack_rating"],
        "away_squad_attack_rating":   asq["squad_attack_rating"],
        "home_squad_midfield_rating": hsq["squad_midfield_rating"],
        "away_squad_midfield_rating": asq["squad_midfield_rating"],
        "home_squad_defense_rating":  hsq["squad_defense_rating"],
        "away_squad_defense_rating":  asq["squad_defense_rating"],
        "home_squad_gk_rating":       hsq["squad_gk_rating"],
        "away_squad_gk_rating":       asq["squad_gk_rating"],
        "home_squad_depth":           hsq["squad_depth"],
        "away_squad_depth":           asq["squad_depth"],
    }
    return pd.DataFrame([row])[MODEL_FEATURE_COLS]


def head_to_head_history(
    results_path: Path,
    home_team: str,
    away_team: str,
    n: int = 5,
) -> pd.DataFrame:
    """Return the most recent ``n`` meetings between two teams."""
    df = pd.read_csv(results_path, parse_dates=["date"])
    mask = (
        ((df["home_team"] == home_team) & (df["away_team"] == away_team))
        | ((df["home_team"] == away_team) & (df["away_team"] == home_team))
    )
    h2h = df.loc[mask].sort_values("date", ascending=False).head(n)
    return h2h[["date", "home_team", "home_score", "away_score",
                "away_team", "tournament"]].reset_index(drop=True)


def historical_h2h_goal_diff(
    results_path: Path,
    home_team: str,
    away_team: str,
) -> float:
    """Cumulative goal differential in all prior meetings (home perspective)."""
    df = pd.read_csv(results_path, parse_dates=["date"])
    mask = (
        ((df["home_team"] == home_team) & (df["away_team"] == away_team))
        | ((df["home_team"] == away_team) & (df["away_team"] == home_team))
    )
    h2h = df.loc[mask]
    if h2h.empty:
        return 0.0
    signed = np.where(
        h2h["home_team"] == home_team,
        h2h["home_score"] - h2h["away_score"],
        h2h["away_score"] - h2h["home_score"],
    )
    return float(signed.sum())


def predict_score(
    feature_row: pd.DataFrame,
    globals_: GlobalAverages,
) -> dict:
    """
    Poisson xG model: estimates expected goals from rolling averages and
    returns the most likely (home_score, away_score) plus the raw xG values.

    home_xg = home_attack_avg * away_defence_avg / global_avg
    away_xg = away_attack_avg * home_defence_avg / global_avg
    """
    from scipy.stats import poisson  # local to avoid hard dep at import time

    home_att = float(feature_row["home_goals_scored_avg"].iloc[0])
    away_def = float(feature_row["away_goals_conceded_avg"].iloc[0])
    away_att = float(feature_row["away_goals_scored_avg"].iloc[0])
    home_def = float(feature_row["home_goals_conceded_avg"].iloc[0])
    avg = max(globals_.avg_goals_scored, 0.01)

    home_xg = float(np.clip(home_att * away_def / avg, 0.15, 6.0))
    away_xg = float(np.clip(away_att * home_def / avg, 0.15, 6.0))

    max_g = 9
    prob_matrix = np.outer(
        poisson.pmf(np.arange(max_g), home_xg),
        poisson.pmf(np.arange(max_g), away_xg),
    )
    h, a = np.unravel_index(np.argmax(prob_matrix), prob_matrix.shape)
    return {
        "home_xg": home_xg,
        "away_xg": away_xg,
        "home_score": int(h),
        "away_score": int(a),
        "prob_matrix": prob_matrix,
    }


if __name__ == "__main__":
    features, gav = build_feature_matrix(
        Path("data/raw/results.csv"),
        Path("data/raw/fifa_ranking.csv"),
    )
    print(features.head())
    print(f"\n{len(features):,} matches, {len(MODEL_FEATURE_COLS)} features.")
    print(f"Target distribution:\n{features['outcome'].value_counts(normalize=True)}")
    print(f"\nGlobal averages:")
    print(f"  goals scored:   {gav.avg_goals_scored:.3f}")
    print(f"  goals conceded: {gav.avg_goals_conceded:.3f}")
    print(f"  win rate:       {gav.avg_win_rate:.3f}")
    print(f"  rank:           {gav.avg_rank:.1f}")
    print(f"  teams tracked:  {len(gav.team_latest_stats)}")
