"""
Build country-level squad strength features from EA FC player ratings.

For each country, takes the top N players by overall rating and computes:
  - squad_avg_rating       : mean overall across the squad
  - squad_top11_rating     : mean of the 11 highest-rated (proxy starting XI)
  - squad_attack_rating    : mean of attackers
  - squad_midfield_rating  : mean of midfielders
  - squad_defense_rating   : mean of defenders
  - squad_gk_rating        : best goalkeeper rating
  - squad_depth            : how many EA-rated players the country has
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


SQUAD_SIZE: int = 26
STARTING_XI: int = 11

# Position buckets (using EA FC's 'position' column)
GOALKEEPER = {"GK"}
DEFENSE = {"CB", "LB", "RB", "LWB", "RWB"}
MIDFIELD = {"CDM", "CM", "CAM", "LM", "RM"}
ATTACK = {"ST", "CF", "LW", "RW", "LF", "RF"}


def load_player_ratings() -> pd.DataFrame:
    """Load EA FC player CSV, keeping only the columns we need."""
    if not config.PLAYERS_CSV.exists():
        raise FileNotFoundError(f"Missing players file: {config.PLAYERS_CSV}")

    df = pd.read_csv(config.PLAYERS_CSV)
    needed = ["firstName", "lastName", "overallRating", "nationality", "position", "positionType"]
    df = df[needed].dropna(subset=["overallRating", "nationality", "position"])
    df["overallRating"] = df["overallRating"].astype(float)
    return df


def compute_country_squad_features(
    players: pd.DataFrame, squad_size: int = SQUAD_SIZE
) -> pd.DataFrame:
    """For each country, take the top `squad_size` rated players and aggregate."""
    top_players = (
        players.sort_values(["nationality", "overallRating"], ascending=[True, False])
        .groupby("nationality")
        .head(squad_size)
    )

    rows = []
    for country, group in top_players.groupby("nationality"):
        gks = group[group["position"].isin(GOALKEEPER)]
        defs = group[group["position"].isin(DEFENSE)]
        mids = group[group["position"].isin(MIDFIELD)]
        atts = group[group["position"].isin(ATTACK)]
        top11 = group.nlargest(STARTING_XI, "overallRating")

        squad_mean = group["overallRating"].mean()

        rows.append({
            "country": country,
            "squad_avg_rating": squad_mean,
            "squad_top11_rating": top11["overallRating"].mean(),
            "squad_attack_rating": atts["overallRating"].mean() if len(atts) else squad_mean,
            "squad_midfield_rating": mids["overallRating"].mean() if len(mids) else squad_mean,
            "squad_defense_rating": defs["overallRating"].mean() if len(defs) else squad_mean,
            "squad_gk_rating": gks["overallRating"].max() if len(gks) else squad_mean,
            "squad_depth": len(group),
        })

    return pd.DataFrame(rows)


def normalize_country_names(country_df: pd.DataFrame) -> pd.DataFrame:
    """Rename EA FC country names to match the football results dataset conventions."""
    # Map: EA FC name -> results.csv name
    name_map = {
        "USA": "United States",
        "Holland": "Netherlands",
        "Ireland": "Republic of Ireland",
        "China": "China PR",
        "Côte d'Ivoire": "Ivory Coast",
        "Congo DR": "DR Congo",
        "Cape Verde Islands": "Cape Verde",
        "Chinese Taipei": "Taiwan",
        "St. Kitts and Nevis": "Saint Kitts and Nevis",
        "St. Lucia": "Saint Lucia",
    }
    country_df = country_df.copy()
    country_df["country"] = country_df["country"].replace(name_map)
    return country_df


def build_country_strength_lookup() -> pd.DataFrame:
    """Main entry: returns one row per country with squad features, names normalized."""
    players = load_player_ratings()
    strength = compute_country_squad_features(players)
    strength = normalize_country_names(strength)
    return strength


def merge_squad_features(
    matches: pd.DataFrame,
    country_strength: pd.DataFrame,
    globals_: Optional[Dict[str, float]] = None,
) -> pd.DataFrame:
    """Attach home + away squad features. Fills missing with global averages."""
    feature_cols = [c for c in country_strength.columns if c != "country"]

    if globals_ is None:
        globals_ = {c: country_strength[c].mean() for c in feature_cols}

    home = country_strength.rename(
        columns={"country": "home_team", **{c: f"home_{c}" for c in feature_cols}}
    )
    away = country_strength.rename(
        columns={"country": "away_team", **{c: f"away_{c}" for c in feature_cols}}
    )

    merged = matches.merge(home, on="home_team", how="left")
    merged = merged.merge(away, on="away_team", how="left")

    # Global-average fallback for countries not in the EA FC database
    for side in ("home", "away"):
        for stat, val in globals_.items():
            col = f"{side}_{stat}"
            if col in merged.columns:
                merged[col] = merged[col].fillna(val)

    return merged


if __name__ == "__main__":
    strength = build_country_strength_lookup()
    print(f"Countries with squad ratings: {len(strength)}")
    print("\nTop 10 by avg rating:")
    print(strength.nlargest(10, "squad_avg_rating")[
        ["country", "squad_avg_rating", "squad_top11_rating", "squad_depth"]
    ].to_string(index=False))
    print("\nBottom 5 by depth (small football nations):")
    print(strength.nsmallest(5, "squad_depth")[["country", "squad_depth"]].to_string(index=False))