"""
app.py
------
Streamlit dashboard for the FIFA Match Outcome Predictor.

UI elements (per the spec):
    * Two team dropdowns (home & away)
    * Predicted probability of Win / Draw / Loss as a bar chart
    * Head-to-Head table of the last 5 meetings
    * Home-Advantage slider (0.0 — no edge, 1.0 — default, 2.0 — strong)
    * Tournament selector + neutral-venue toggle (tweak realism further)

Runs on the model artifact produced by ``model_training.py``.
Teams never seen during training are silently handled by
:meth:`GlobalAverages.stats_for`, which falls back to dataset-wide means.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from data_preprocessing import (
    TOURNAMENT_IMPORTANCE,
    build_live_feature_row,
    head_to_head_history,
    historical_h2h_goal_diff,
    predict_score,
)
from model_training import MODEL_PATH, load_model
from world_cup_2026 import GROUPS, simulate_tournament

RESULTS_PATH: Path = Path("data/raw/results.csv")

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="FIFA Match Outcome Predictor",
    page_icon="⚽",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained model …")
def load_artifact() -> dict[str, Any]:
    """Load the persisted model payload once per session."""
    if not MODEL_PATH.exists():
        st.error(
            "No trained model found. Run `python model_training.py` first "
            "to generate `artifacts/model.joblib`."
        )
        st.stop()
    return load_model(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_team_list() -> list[str]:
    """Return the sorted union of teams that appear as home or away."""
    df = pd.read_csv(RESULTS_PATH, usecols=["home_team", "away_team"])
    teams = sorted(set(df["home_team"]).union(df["away_team"]))
    return teams


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
def render_header(payload: dict[str, Any]) -> None:
    """Render the app header + model-card info strip."""
    st.title("⚽ FIFA Match Outcome Predictor")
    st.caption(
        "Predicts Win / Draw / Loss probabilities from the home team's "
        "perspective using rolling form, FIFA rankings, and head-to-head history."
    )

    cv = payload["cv_results"]
    cols = st.columns(3)
    cols[0].metric("Active model", payload["model_name"])
    cols[1].metric(
        "CV log-loss",
        f"{cv[payload['model_name']]['mean_log_loss']:.4f}",
        help="Mean across 5 TimeSeriesSplit folds. Lower is better.",
    )
    cols[2].metric(
        "CV accuracy",
        f"{cv[payload['model_name']]['mean_accuracy']:.1%}",
        help="Mean across 5 TimeSeriesSplit folds.",
    )


def render_controls(teams: list[str]) -> dict[str, Any]:
    """Render all input widgets and return the user's selections."""
    st.subheader("Match setup")
    c1, c2 = st.columns(2)
    home_team = c1.selectbox("🏠 Home team", teams,
                             index=teams.index("Brazil") if "Brazil" in teams else 0)
    away_candidates = [t for t in teams if t != home_team]
    away_team = c2.selectbox("✈️ Away team", away_candidates,
                             index=(away_candidates.index("Argentina")
                                    if "Argentina" in away_candidates else 0))

    c3, c4 = st.columns(2)
    tournament = c3.selectbox(
        "Tournament",
        list(TOURNAMENT_IMPORTANCE.keys()),
        help="Affects the tournament-importance feature fed to the model.",
    )
    is_neutral = c4.checkbox(
        "Neutral venue",
        value=False,
        help="Tick for a neutral-ground match (e.g. a World Cup game).",
    )

    home_advantage = st.slider(
        "Home-advantage multiplier",
        min_value=0.0, max_value=2.0, value=1.0, step=0.05,
        help=(
            "Multiplier applied to the home team's rolling goals-scored "
            "and win-rate. 1.0 = default; <1.0 = hostile crowd / travel; "
            ">1.0 = passionate home support."
        ),
    )
    return {
        "home_team": home_team, "away_team": away_team,
        "tournament": tournament, "is_neutral": is_neutral,
        "home_advantage": home_advantage,
    }


def render_prediction(
    payload: dict[str, Any],
    controls: dict[str, Any],
) -> None:
    """Score the match, render probabilities + predicted scoreline."""
    st.subheader("📊 Predicted outcome")
    h2h_gd = historical_h2h_goal_diff(
        RESULTS_PATH, controls["home_team"], controls["away_team"]
    )
    X_live = build_live_feature_row(
        home_team=controls["home_team"],
        away_team=controls["away_team"],
        globals_=payload["global_averages"],
        h2h_goal_diff=h2h_gd,
        tournament=controls["tournament"],
        is_neutral=controls["is_neutral"],
        home_advantage=controls["home_advantage"],
    )

    proba = payload["model"].predict_proba(X_live)[0]
    classes = payload["label_encoder"].classes_

    label_map = {
        "Win":  f"{controls['home_team']} Win",
        "Draw": "Draw",
        "Loss": f"{controls['away_team']} Win",
    }
    prob_df = (
        pd.DataFrame({
            "Outcome": [label_map[c] for c in classes],
            "Probability": proba,
        })
        .sort_values("Probability", ascending=False)
        .reset_index(drop=True)
    )

    chart_col, metric_col = st.columns([2, 1])
    chart_col.bar_chart(prob_df.set_index("Outcome"), height=280)

    top = prob_df.iloc[0]
    metric_col.metric("Most likely outcome", top["Outcome"], f"{top['Probability']:.1%}")
    for _, row in prob_df.iterrows():
        metric_col.write(f"• **{row['Outcome']}** — {row['Probability']:.1%}")

    # Predicted score
    score = predict_score(X_live, payload["global_averages"])
    st.subheader("⚽ Predicted score")
    sc1, sc2, sc3 = st.columns(3)
    sc1.metric(controls["home_team"], score["home_score"])
    sc2.metric("xG", f"{score['home_xg']:.2f}  –  {score['away_xg']:.2f}",
               help="Expected goals (Poisson model)")
    sc3.metric(controls["away_team"], score["away_score"])

    known_teams = set(payload["global_averages"].team_latest_stats.keys())
    unseen = [t for t in (controls["home_team"], controls["away_team"])
              if t not in known_teams]
    if unseen:
        st.info(
            "ℹ️ No historical data for "
            f"**{', '.join(unseen)}** — using dataset-wide averages. "
            "Treat these predictions as weakly informed priors."
        )


def render_h2h(controls: dict[str, Any]) -> None:
    """Render the head-to-head table of the last 5 meetings."""
    st.subheader("🤝 Head-to-Head — last 5 meetings")
    h2h = head_to_head_history(
        RESULTS_PATH, controls["home_team"], controls["away_team"], n=5
    )
    if h2h.empty:
        st.write("No prior meetings found in the dataset.")
        return

    display = h2h.copy()
    display["Score"] = display["home_score"].astype(str) + " – " + display["away_score"].astype(str)
    display["Date"] = display["date"].dt.strftime("%Y-%m-%d")
    display = display[["Date", "home_team", "Score", "away_team", "tournament"]]
    display.columns = ["Date", "Home", "Score", "Away", "Tournament"]
    st.dataframe(display, use_container_width=True, hide_index=True)

    # Mini summary
    home, away = controls["home_team"], controls["away_team"]
    wins  = int(((h2h["home_team"] == home) & (h2h["home_score"] > h2h["away_score"])).sum()
                + ((h2h["away_team"] == home) & (h2h["away_score"] > h2h["home_score"])).sum())
    draws = int((h2h["home_score"] == h2h["away_score"]).sum())
    losses = len(h2h) - wins - draws
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{home} wins", wins)
    c2.metric("Draws", draws)
    c3.metric(f"{away} wins", losses)

def render_squad_comparison(controls: dict[str, Any], payload: dict[str, Any]) -> None:
    """Side-by-side squad strength comparison from EA FC ratings."""
    home_team = controls["home_team"]
    away_team = controls["away_team"]
    home_squad = payload["global_averages"].squad_for(home_team)
    away_squad = payload["global_averages"].squad_for(away_team)

    st.subheader("Squad strength")
    st.caption(
        "Per-country squad ratings derived from the top 26 EA FC-rated players. "
        "Ratings scale 0–99."
    )

    metrics = [
        ("squad_avg_rating", "Squad average"),
        ("squad_top11_rating", "Top XI"),
        ("squad_attack_rating", "Attack"),
        ("squad_midfield_rating", "Midfield"),
        ("squad_defense_rating", "Defense"),
        ("squad_gk_rating", "Best GK"),
    ]

    rows = []
    for key, label in metrics:
        h = home_squad[key]
        a = away_squad[key]
        if h > a:
            edge = f"← {home_team} (+{h - a:.1f})"
        elif a > h:
            edge = f"{away_team} → (+{a - h:.1f})"
        else:
            edge = "Even"
        rows.append({
            home_team: round(h, 1),
            "Metric": label,
            away_team: round(a, 1),
            "Edge": edge,
        })

    df = pd.DataFrame(rows)
    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True,
        column_config={
            home_team: st.column_config.ProgressColumn(
                home_team, min_value=0, max_value=99, format="%.1f",
            ),
            away_team: st.column_config.ProgressColumn(
                away_team, min_value=0, max_value=99, format="%.1f",
            ),
        },
    )

    # Highlight if a team is using fallback averages (no EA FC data)
    known_squads = set(payload["global_averages"].team_squad_stats.keys())
    unknown = [t for t in (home_team, away_team) if t not in known_squads]
    if unknown:
        st.caption(
            f"ℹ️ No squad data for **{', '.join(unknown)}** — "
            "using dataset-wide squad averages."
        )

def render_model_comparison(payload: dict[str, Any]) -> None:
    """Side bar: the full CV report for both candidate models."""
    with st.sidebar:
        st.header("🔬 Model comparison")
        st.caption("5-fold TimeSeriesSplit cross-validation")
        cv = payload["cv_results"]
        for name, metrics in cv.items():
            is_winner = name == payload["model_name"]
            st.markdown(f"**{name}**{' 🏆' if is_winner else ''}")
            st.write(
                f"log-loss: {metrics['mean_log_loss']:.4f} "
                f"± {metrics['std_log_loss']:.4f}"
            )
            st.write(
                f"accuracy: {metrics['mean_accuracy']:.1%} "
                f"± {metrics['std_accuracy']:.1%}"
            )
            st.divider()
        st.caption(
            "TimeSeriesSplit trains on past matches only and validates on "
            "the next contiguous block — no look-ahead leakage."
        )


def render_world_cup(payload: dict[str, Any]) -> None:
    """Simulate and display the full 2026 FIFA World Cup bracket."""
    st.subheader("🏆 2026 FIFA World Cup Predictor")
    st.caption(
        "Simulates all 104 matches using the Poisson xG model for scores and "
        "the trained classifier to resolve knockout draws."
    )

    if st.button("▶ Simulate Tournament", type="primary"):
        with st.spinner("Simulating 104 matches …"):
            result = simulate_tournament(
                payload["model"],
                payload["label_encoder"],
                payload["global_averages"],
            )
        st.session_state["wc_result"] = result

    if "wc_result" not in st.session_state:
        st.info("Click **Simulate Tournament** to generate predictions.")
        return

    result = st.session_state["wc_result"]
    gs = result["group_stage"]
    knockout = result["knockout"]
    champion = result["champion"]

    st.success(f"🏅 Predicted Champion: **{champion}**")

    # ---- Group stage --------------------------------------------------------
    st.markdown("### Group Stage")
    group_keys = list(GROUPS.keys())
    # Display groups in rows of 3
    for row_start in range(0, len(group_keys), 3):
        cols = st.columns(3)
        for col_idx, g in enumerate(group_keys[row_start:row_start + 3]):
            with cols[col_idx]:
                standings = gs["standings"][g]
                q_teams = {gs["first"][group_keys.index(g)].team,
                           gs["second"][group_keys.index(g)].team}
                # Check if this group's third is a best third
                best_third_teams = {s.team for s in gs["best_thirds"]}
                third_team = gs["third"][group_keys.index(g)].team

                rows = []
                for i, s in enumerate(standings):
                    qualifier = ""
                    if s.team in q_teams:
                        qualifier = " ✅"
                    elif s.team == third_team and s.team in best_third_teams:
                        qualifier = " 🔵"
                    rows.append({
                        "": f"{i+1}",
                        "Team": s.team + qualifier,
                        "Pts": s.points,
                        "GD": s.gd,
                        "GF": s.gf,
                    })
                df = pd.DataFrame(rows)
                st.markdown(f"**Group {g}**")
                st.dataframe(df, hide_index=True, use_container_width=True)

    st.caption("✅ Qualified  🔵 Best third-place qualifier")

    # ---- Match results per group --------------------------------------------
    with st.expander("📋 Group stage match results"):
        for g in group_keys:
            st.markdown(f"**Group {g}**")
            rows = [
                {"Home": r.home, "Score": r.score_str, "Away": r.away,
                 "Home xG": f"{r.home_xg:.2f}", "Away xG": f"{r.away_xg:.2f}"}
                for r in gs["matches"][g]
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    # ---- Knockout rounds ----------------------------------------------------
    st.markdown("### Knockout Stage")
    round_order = ["Round of 32", "Round of 16", "Quarterfinals",
                   "Semifinals", "Third Place", "Final"]

    for rname in round_order:
        if rname not in knockout:
            continue
        rdata = knockout[rname]
        with st.expander(f"**{rname}**", expanded=(rname == "Final")):
            rows = []
            for r in rdata["results"]:
                winner_marker_h = " 🏆" if r.home_score > r.away_score else ""
                winner_marker_a = " 🏆" if r.away_score > r.home_score else ""
                rows.append({
                    "Home": r.home + winner_marker_h,
                    "Score": r.score_str,
                    "Away": r.away + winner_marker_a,
                    "Home xG": f"{r.home_xg:.2f}",
                    "Away xG": f"{r.away_xg:.2f}",
                })
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)


def main() -> None:
    payload = load_artifact()
    teams = load_team_list()

    render_header(payload)
    render_model_comparison(payload)

    tab1, tab2 = st.tabs(["🎯 Match Predictor", "🏆 World Cup 2026"])

    with tab1:
        controls = render_controls(teams)
        st.divider()
        render_prediction(payload, controls)
        st.divider()
        render_squad_comparison(controls, payload)
        st.divider()
        render_h2h(controls)

    with tab2:
        render_world_cup(payload)


if __name__ == "__main__":
    main()
