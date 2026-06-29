"""
generate_sample_data.py
-----------------------
Generates two CSV files that mirror the column schema of the two
most widely-used FIFA datasets on Kaggle:

    1. `results.csv`       (Mart Jürisoo - "International football results from 1872 to 2024")
       columns: date, home_team, away_team, home_score, away_score,
                tournament, city, country, neutral

    2. `fifa_ranking.csv`  (FIFA World Ranking, Kaggle)
       columns: rank, country_full, country_abrv, total_points,
                previous_points, rank_change, confederation, rank_date

If real Kaggle CSVs are dropped into ./data/ with the same filenames,
the downstream modules work unchanged.
"""

from __future__ import annotations

import random
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

RNG_SEED: int = 42
np.random.seed(RNG_SEED)
random.seed(RNG_SEED)

TEAMS: dict[str, dict] = {
    "France":       {"strength": 9.2, "conf": "UEFA", "abrv": "FRA", "city": "Paris"},
    "Germany":      {"strength": 8.9, "conf": "UEFA", "abrv": "GER", "city": "Berlin"},
    "Spain":        {"strength": 9.0, "conf": "UEFA", "abrv": "ESP", "city": "Madrid"},
    "England":      {"strength": 8.8, "conf": "UEFA", "abrv": "ENG", "city": "London"},
    "Portugal":     {"strength": 8.7, "conf": "UEFA", "abrv": "POR", "city": "Lisbon"},
    "Netherlands":  {"strength": 8.6, "conf": "UEFA", "abrv": "NED", "city": "Amsterdam"},
    "Italy":        {"strength": 8.7, "conf": "UEFA", "abrv": "ITA", "city": "Rome"},
    "Belgium":      {"strength": 8.5, "conf": "UEFA", "abrv": "BEL", "city": "Brussels"},
    "Croatia":      {"strength": 8.2, "conf": "UEFA", "abrv": "CRO", "city": "Zagreb"},
    "Denmark":      {"strength": 7.8, "conf": "UEFA", "abrv": "DEN", "city": "Copenhagen"},
    "Switzerland":  {"strength": 7.6, "conf": "UEFA", "abrv": "SUI", "city": "Bern"},
    "Poland":       {"strength": 7.5, "conf": "UEFA", "abrv": "POL", "city": "Warsaw"},
    "Serbia":       {"strength": 7.3, "conf": "UEFA", "abrv": "SRB", "city": "Belgrade"},
    "Wales":        {"strength": 7.2, "conf": "UEFA", "abrv": "WAL", "city": "Cardiff"},
    "Ukraine":      {"strength": 7.4, "conf": "UEFA", "abrv": "UKR", "city": "Kyiv"},
    "Turkey":       {"strength": 7.3, "conf": "UEFA", "abrv": "TUR", "city": "Istanbul"},
    "Sweden":       {"strength": 7.5, "conf": "UEFA", "abrv": "SWE", "city": "Stockholm"},
    "Austria":      {"strength": 7.2, "conf": "UEFA", "abrv": "AUT", "city": "Vienna"},
    "Czech Republic": {"strength": 7.2, "conf": "UEFA", "abrv": "CZE", "city": "Prague"},
    "Norway":       {"strength": 7.3, "conf": "UEFA", "abrv": "NOR", "city": "Oslo"},
    "Scotland":     {"strength": 7.0, "conf": "UEFA", "abrv": "SCO", "city": "Glasgow"},
    "Brazil":       {"strength": 9.4, "conf": "CONMEBOL", "abrv": "BRA", "city": "Rio de Janeiro"},
    "Argentina":    {"strength": 9.3, "conf": "CONMEBOL", "abrv": "ARG", "city": "Buenos Aires"},
    "Uruguay":      {"strength": 8.3, "conf": "CONMEBOL", "abrv": "URU", "city": "Montevideo"},
    "Colombia":     {"strength": 7.8, "conf": "CONMEBOL", "abrv": "COL", "city": "Bogota"},
    "Chile":        {"strength": 7.7, "conf": "CONMEBOL", "abrv": "CHI", "city": "Santiago"},
    "Peru":         {"strength": 7.4, "conf": "CONMEBOL", "abrv": "PER", "city": "Lima"},
    "Ecuador":      {"strength": 7.0, "conf": "CONMEBOL", "abrv": "ECU", "city": "Quito"},
    "Paraguay":     {"strength": 7.1, "conf": "CONMEBOL", "abrv": "PAR", "city": "Asuncion"},
    "Mexico":       {"strength": 7.8, "conf": "CONCACAF", "abrv": "MEX", "city": "Mexico City"},
    "USA":          {"strength": 7.5, "conf": "CONCACAF", "abrv": "USA", "city": "Washington"},
    "Canada":       {"strength": 6.8, "conf": "CONCACAF", "abrv": "CAN", "city": "Toronto"},
    "Costa Rica":   {"strength": 6.5, "conf": "CONCACAF", "abrv": "CRC", "city": "San Jose"},
    "Japan":        {"strength": 7.6, "conf": "AFC", "abrv": "JPN", "city": "Tokyo"},
    "South Korea":  {"strength": 7.4, "conf": "AFC", "abrv": "KOR", "city": "Seoul"},
    "Iran":         {"strength": 6.9, "conf": "AFC", "abrv": "IRN", "city": "Tehran"},
    "Saudi Arabia": {"strength": 6.5, "conf": "AFC", "abrv": "KSA", "city": "Riyadh"},
    "Australia":    {"strength": 7.0, "conf": "AFC", "abrv": "AUS", "city": "Sydney"},
    "Qatar":        {"strength": 6.3, "conf": "AFC", "abrv": "QAT", "city": "Doha"},
    "Morocco":      {"strength": 7.5, "conf": "CAF", "abrv": "MAR", "city": "Rabat"},
    "Senegal":      {"strength": 7.4, "conf": "CAF", "abrv": "SEN", "city": "Dakar"},
    "Egypt":        {"strength": 7.3, "conf": "CAF", "abrv": "EGY", "city": "Cairo"},
    "Nigeria":      {"strength": 7.5, "conf": "CAF", "abrv": "NGA", "city": "Abuja"},
    "Algeria":      {"strength": 7.4, "conf": "CAF", "abrv": "ALG", "city": "Algiers"},
    "Ghana":        {"strength": 6.8, "conf": "CAF", "abrv": "GHA", "city": "Accra"},
    "Tunisia":      {"strength": 6.7, "conf": "CAF", "abrv": "TUN", "city": "Tunis"},
    "Cameroon":     {"strength": 6.8, "conf": "CAF", "abrv": "CMR", "city": "Yaounde"},
    "Ivory Coast":  {"strength": 7.1, "conf": "CAF", "abrv": "CIV", "city": "Abidjan"},
}

TOURNAMENT_WEIGHTS: dict[str, float] = {
    "Friendly": 0.45,
    "FIFA World Cup qualification": 0.20,
    "UEFA Euro qualification": 0.10,
    "UEFA Nations League": 0.08,
    "AFCON qualification": 0.05,
    "Copa America": 0.03,
    "FIFA World Cup": 0.03,
    "UEFA Euro": 0.02,
    "Gold Cup": 0.02,
    "Asian Cup": 0.02,
}


def _expected_goals(strength_a: float, strength_b: float, home_adv: float) -> float:
    """Convert a latent strength differential into an expected goal rate."""
    diff = (strength_a + home_adv) - strength_b
    return max(0.15, 1.3 + 0.35 * diff)


def generate_results(n_matches: int = 8000) -> pd.DataFrame:
    """Simulate ``n_matches`` international football results."""
    start = datetime(2014, 1, 1)
    end = datetime(2024, 12, 31)
    span_days = (end - start).days
    team_list = list(TEAMS.keys())
    rows: list[dict] = []

    for _ in range(n_matches):
        home, away = random.sample(team_list, 2)
        match_date = start + timedelta(days=random.randint(0, span_days))
        tournament = np.random.choice(
            list(TOURNAMENT_WEIGHTS.keys()),
            p=list(TOURNAMENT_WEIGHTS.values()),
        )
        neutral = tournament in {"FIFA World Cup", "UEFA Euro", "Copa America",
                                 "Gold Cup", "Asian Cup"} and random.random() < 0.75

        home_adv = 0.0 if neutral else 0.4
        lam_home = _expected_goals(TEAMS[home]["strength"],
                                   TEAMS[away]["strength"], home_adv)
        lam_away = _expected_goals(TEAMS[away]["strength"],
                                   TEAMS[home]["strength"], 0.0)

        home_score = int(np.random.poisson(lam_home))
        away_score = int(np.random.poisson(lam_away))

        if neutral:
            host_country = random.choice(team_list)
            city = TEAMS[host_country]["city"]
            country = host_country
        else:
            city = TEAMS[home]["city"]
            country = home

        rows.append({
            "date": match_date.strftime("%Y-%m-%d"),
            "home_team": home,
            "away_team": away,
            "home_score": home_score,
            "away_score": away_score,
            "tournament": tournament,
            "city": city,
            "country": country,
            "neutral": neutral,
        })

    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    return df


def generate_rankings(results_df: pd.DataFrame) -> pd.DataFrame:
    """Build monthly FIFA-style rankings derived from rolling form."""
    results = results_df.copy()
    results["date"] = pd.to_datetime(results["date"])
    start, end = results["date"].min(), results["date"].max()
    dates = pd.date_range(start, end, freq="MS")
    ranking_rows: list[dict] = []

    for snapshot_date in dates:
        past = results[results["date"] < snapshot_date].tail(2000)
        pts: dict[str, float] = {t: 0.0 for t in TEAMS}
        for _, row in past.iterrows():
            gd = row["home_score"] - row["away_score"]
            if gd > 0:
                pts[row["home_team"]] += 3 + 0.1 * gd
            elif gd < 0:
                pts[row["away_team"]] += 3 - 0.1 * gd
            else:
                pts[row["home_team"]] += 1
                pts[row["away_team"]] += 1

        max_pts = max(pts.values()) or 1.0
        scaled = {t: 800 + 1100 * (p / max_pts) for t, p in pts.items()}
        ordered = sorted(scaled.items(), key=lambda x: -x[1])

        for rank, (team, total_points) in enumerate(ordered, start=1):
            ranking_rows.append({
                "rank": rank,
                "country_full": team,
                "country_abrv": TEAMS[team]["abrv"],
                "total_points": round(total_points, 2),
                "previous_points": round(total_points * np.random.uniform(0.97, 1.03), 2),
                "rank_change": np.random.randint(-3, 4),
                "confederation": TEAMS[team]["conf"],
                "rank_date": snapshot_date.strftime("%Y-%m-%d"),
            })

    return pd.DataFrame(ranking_rows)


def main(out_dir: Path = Path("data")) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Generating match results …")
    results = generate_results(n_matches=8000)
    results.to_csv(out_dir / "results.csv", index=False)
    print(f"  → {out_dir / 'results.csv'}  ({len(results):,} rows)")
    print("Generating monthly FIFA rankings …")
    rankings = generate_rankings(results)
    rankings.to_csv(out_dir / "fifa_ranking.csv", index=False)
    print(f"  → {out_dir / 'fifa_ranking.csv'}  ({len(rankings):,} rows)")


if __name__ == "__main__":
    main()
