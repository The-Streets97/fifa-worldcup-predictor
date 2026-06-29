# FIFA Match Outcome Predictor

Predict Win / Draw / Loss probabilities for any pair of international football
teams using historical match results + FIFA rankings. Clean modular stack:
Pandas feature engineering → scikit-learn / XGBoost pipeline → Streamlit UI.

## Quickstart

```bash
pip install -r requirements.txt

# 1. Generate sample CSVs (or drop real Kaggle files into ./data/ — see below)
python generate_sample_data.py

# 2. Engineer features, train & compare RF vs XGBoost, persist the winner
python model_training.py

# 3. Launch the dashboard
streamlit run app.py
```

## Project layout

```
fifa_predictor/
├── data/
│   ├── results.csv            # matches (Kaggle "International football results" schema)
│   └── fifa_ranking.csv       # monthly rankings (Kaggle "FIFA World Ranking" schema)
├── artifacts/
│   └── model.joblib           # model + encoder + GlobalAverages bundle
├── generate_sample_data.py    # synthetic data generator (fallback if offline)
├── data_preprocessing.py      # Pandas feature engineering
├── model_training.py          # sklearn Pipeline + TimeSeriesSplit CV
├── app.py                     # Streamlit dashboard
├── requirements.txt
└── README.md
```

## Using the real Kaggle data

The code is written against the exact column schemas of two popular Kaggle
datasets. Download them and drop them into `./data/` with the names below —
no code changes required.

| File                  | Source                                                             |
|-----------------------|--------------------------------------------------------------------|
| `data/results.csv`    | [International football results from 1872 to 2024](https://www.kaggle.com/datasets/martj42/international-football-results-from-1872-to-2017) |
| `data/fifa_ranking.csv` | [FIFA World Ranking 1992–2024](https://www.kaggle.com/datasets/cashncarry/fifaworldranking) |

Expected columns:

- `results.csv` → `date, home_team, away_team, home_score, away_score, tournament, city, country, neutral`
- `fifa_ranking.csv` → `rank, country_full, country_abrv, total_points, previous_points, rank_change, confederation, rank_date`

Then re-run `python model_training.py` to retrain on the real data.

## Features produced

For each match, after strict no-leakage shifting:

| Feature | Description |
|---|---|
| `home_goals_scored_avg`, `away_goals_scored_avg` | Rolling mean goals scored over previous 10 matches |
| `home_goals_conceded_avg`, `away_goals_conceded_avg` | Rolling mean goals conceded over previous 10 matches |
| `home_win_rate`, `away_win_rate` | Rolling win rate over previous 10 matches |
| `home_rank`, `away_rank`, `home_total_points`, `away_total_points` | As-of FIFA ranking snapshots |
| `rank_diff`, `points_diff` | Differentials (positive favours home) |
| `h2h_goal_diff` | Cumulative head-to-head goal diff across all prior meetings |
| `home_rest_days`, `away_rest_days` | Days since each team's last fixture |
| `tournament_importance` | Weight (1.0 friendly → 4.0 World Cup) |
| `is_neutral` | 1 if neutral venue else 0 |

## Modelling

Two candidates compared inside a `Pipeline(StandardScaler → clf)`:

1. `RandomForestClassifier` — 400 trees, `class_weight="balanced_subsample"`.
2. `XGBClassifier` — 500 trees, `multi:softprob`.

**Validation:** `TimeSeriesSplit(n_splits=5)`. Each fold trains on an expanding
window of **past** matches only and validates on the next contiguous block —
the only honest way to evaluate a match-prediction model.

**Primary metric:** Log Loss (calibration matters — the UI shows probabilities).
**Secondary metric:** Accuracy.

The winner by mean log-loss is refit on the full dataset and persisted to
`artifacts/model.joblib` alongside the `LabelEncoder` and a `GlobalAverages`
snapshot.

Example run on the synthetic dataset (8k matches):

```
RandomForest   log-loss = 1.0462 ± 0.0082   accuracy = 46.0% ± 1.0%   🏆
XGBoost        log-loss = 1.1245 ± 0.0579   accuracy = 45.7% ± 2.1%
```

## Handling unseen teams

If a user selects a team that never appeared in training (for example a newly
eligible nation, or a custom team name), `GlobalAverages.stats_for()`
transparently substitutes dataset-wide means for every numeric feature, so
`predict_proba` never crashes. The UI surfaces an explicit info banner when
imputation happens — the user always knows when the model is relying on priors.

## Streamlit UI

- Home & away team dropdowns
- Tournament selector + neutral-venue toggle
- Home-advantage slider (0.0 → 2.0, multiplier on home goals/win-rate)
- Bar chart of Win / Draw / Loss probabilities (labelled with team names)
- Head-to-Head table of the last 5 meetings with W/D/L tally
- Sidebar with both models' CV results and a leakage note

## Coding standards

- **Type hints** on every public function.
- **Modular**: preprocessing, training, and UI are separate importable modules.
- **No data leakage**: rolling features use `shift(1)`; rankings use
  `merge_asof(direction='backward')`; CV uses `TimeSeriesSplit`.
- **Graceful degradation**: unseen teams → `GlobalAverages`, no crashes.
