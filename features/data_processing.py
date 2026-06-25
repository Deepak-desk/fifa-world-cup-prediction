"""
data_processing.py — Feature engineering pipeline for FIFA WC 2026.

Processes 15,845+ international matches (2000–present) to produce:
  - processed_features.csv  : model-ready feature matrix
  - elo_history.csv         : Elo rating history for all teams

Design Decisions
----------------
- Elo K-factor varies by tournament type (60 for WC, 40 for continental, 35 qual, 30 other)
- All features are computed from data *before* the current match (no leakage)
- Elo is updated *after* features are recorded (no leakage)
- History from 2000+ is used for feature warmup; training only uses 2010+
- Rolling windows (last-10) used for goal averages, not all-time means
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
import os

import numpy as np
import pandas as pd

from config.config import (
    RESULTS_PATH, MATCHES_PATH,
    HISTORY_START_YEAR, TRAIN_START_YEAR,
    DEFAULT_ELO, UNBEATEN_STREAK_CAP, ROLLING_GOALS_WINDOW, DAYS_SINCE_CAP,
    HOST_TEAMS,
)
from utils.utils import (
    setup_logging, get_continent, get_elo_k,
    get_tournament_importance, expected_score, match_result_label,
)

logger = setup_logging(__name__)


def calculate_world_cup_experience(team_name: str, matches_df: pd.DataFrame) -> int:
    """
    Count historical World Cup appearances for a team from the matches dataset.

    Args:
        team_name: Team to look up.
        matches_df: DataFrame with 'home_team_name' and 'away_team_name' columns.

    Returns:
        Number of World Cup matches the team has played, or 0 if data unavailable.
    """
    if matches_df.empty:
        return 0
    home = matches_df["home_team_name"] == team_name
    away = matches_df["away_team_name"] == team_name
    return int((home | away).sum())


def process_data() -> None:
    """
    Main pipeline: load raw results, compute Elo and features, save outputs.

    Raises:
        FileNotFoundError: If the main results CSV is not found.
    """
    logger.info("Loading raw match data from %s", RESULTS_PATH)

    if not os.path.exists(RESULTS_PATH):
        raise FileNotFoundError(f"Results CSV not found at: {RESULTS_PATH}")

    df = pd.read_csv(RESULTS_PATH)

    # Load World Cup matches for experience feature (non-critical)
    try:
        matches_df = pd.read_csv(MATCHES_PATH)
        logger.info("Loaded %d WC match records for experience feature", len(matches_df))
    except FileNotFoundError:
        logger.warning("matches.csv not found at %s — world_cup_experience will be 0", MATCHES_PATH)
        matches_df = pd.DataFrame(columns=["home_team_name", "away_team_name"])
    except Exception as exc:
        logger.warning("Could not parse matches.csv (%s) — world_cup_experience will be 0", exc)
        matches_df = pd.DataFrame(columns=["home_team_name", "away_team_name"])

    # ── Preprocessing ─────────────────────────────────────────────────────────
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_team", "away_team", "home_score", "away_score"])
    df = df.drop_duplicates(subset=["date", "home_team", "away_team"])
    df = df[df["date"].dt.year >= HISTORY_START_YEAR].copy()
    df = df.sort_values("date").reset_index(drop=True)

    logger.info("Processing %d matches from %d onwards", len(df), HISTORY_START_YEAR)

    # ── State Dictionaries ────────────────────────────────────────────────────
    elo_ratings: dict[str, float] = {}
    elo_history: list[dict] = []
    team_history: dict[str, dict] = {}
    features: list[dict] = []

    def _init_team(team: str) -> None:
        if team not in elo_ratings:
            elo_ratings[team] = float(DEFAULT_ELO)
            team_history[team] = {
                "results":         [],   # 1=win, 0=not win
                "points":          [],   # 3/1/0
                "goals_scored":    [],
                "goals_conceded":  [],
                "goal_diffs":      [],
                "opponent_elos":   [],
                "last_date":       None,
                "unbeaten":        0,    # capped streak
                "clean_sheets":    [],   # 1 if goals_conceded == 0
            }

    logger.info("Computing Elo ratings and features match-by-match...")

    for _, row in df.iterrows():
        date       = row["date"]
        home       = row["home_team"]
        away       = row["away_team"]
        home_score = int(row["home_score"])
        away_score = int(row["away_score"])
        neutral    = int(row.get("neutral", 0))
        tournament = row.get("tournament", "Friendly")

        _init_team(home)
        _init_team(away)

        elo_a = elo_ratings[home]
        elo_b = elo_ratings[away]

        # Outcome from home team perspective
        if home_score > away_score:
            actual_a, actual_b = 1.0, 0.0
        elif home_score == away_score:
            actual_a, actual_b = 0.5, 0.5
        else:
            actual_a, actual_b = 0.0, 1.0

        exp_a = expected_score(elo_a, elo_b)
        exp_b = expected_score(elo_b, elo_a)

        K = get_elo_k(tournament)
        elo_a_new = elo_a + K * (actual_a - exp_a)
        elo_b_new = elo_b + K * (actual_b - exp_b)

        elo_history.append({"date": date, "team": home, "elo_before": elo_a, "elo_after": elo_a_new})
        elo_history.append({"date": date, "team": away, "elo_before": elo_b, "elo_after": elo_b_new})

        # ── Feature Calculation — uses data BEFORE this match ─────────────────
        h = team_history[home]
        a = team_history[away]

        w = ROLLING_GOALS_WINDOW

        # Form: last-5 win rate
        h_last5_wr = (sum(h["results"][-5:]) / 5) if len(h["results"]) >= 5 else (sum(h["results"]) / max(len(h["results"]), 1) if h["results"] else 0.5)
        a_last5_wr = (sum(a["results"][-5:]) / 5) if len(a["results"]) >= 5 else (sum(a["results"]) / max(len(a["results"]), 1) if a["results"] else 0.5)

        # Rolling average goals (last-10, not all-time)
        h_avg_scored   = float(np.mean(h["goals_scored"][-w:]))   if h["goals_scored"]   else 1.0
        a_avg_scored   = float(np.mean(a["goals_scored"][-w:]))   if a["goals_scored"]   else 1.0
        h_avg_conceded = float(np.mean(h["goals_conceded"][-w:])) if h["goals_conceded"] else 1.0
        a_avg_conceded = float(np.mean(a["goals_conceded"][-w:])) if a["goals_conceded"] else 1.0

        # Last 10 goal difference
        h_gd10 = float(np.sum(h["goal_diffs"][-10:])) if h["goal_diffs"] else 0.0
        a_gd10 = float(np.sum(a["goal_diffs"][-10:])) if a["goal_diffs"] else 0.0

        # World Cup experience
        wc_exp_home = calculate_world_cup_experience(home, matches_df)
        wc_exp_away = calculate_world_cup_experience(away, matches_df)

        # Average opponent Elo (last-10)
        h_avg_opp_elo = float(np.mean(h["opponent_elos"][-10:])) if h["opponent_elos"] else float(DEFAULT_ELO)
        a_avg_opp_elo = float(np.mean(a["opponent_elos"][-10:])) if a["opponent_elos"] else float(DEFAULT_ELO)

        # Points momentum
        h_last3_pts  = float(sum(h["points"][-3:]))  if h["points"] else 4.5
        a_last3_pts  = float(sum(a["points"][-3:]))  if a["points"] else 4.5
        h_last10_pts = float(sum(h["points"][-10:])) if h["points"] else 15.0
        a_last10_pts = float(sum(a["points"][-10:])) if a["points"] else 15.0

        # Unbeaten streak (capped)
        h_unbeaten = min(h["unbeaten"], UNBEATEN_STREAK_CAP)
        a_unbeaten = min(a["unbeaten"], UNBEATEN_STREAK_CAP)

        # Host bonus
        h_host = 1 if home in HOST_TEAMS else 0
        a_host = 1 if away in HOST_TEAMS else 0

        # Same confederation
        same_conf = 1 if get_continent(home) == get_continent(away) else 0

        # Days since last match (fatigue/freshness)
        h_days = min((date - h["last_date"]).days, DAYS_SINCE_CAP) if h["last_date"] is not None else 90
        a_days = min((date - a["last_date"]).days, DAYS_SINCE_CAP) if a["last_date"] is not None else 90

        # Goals last 5
        h_goals_sc5  = float(np.mean(h["goals_scored"][-5:]))   if h["goals_scored"]   else 1.0
        a_goals_sc5  = float(np.mean(a["goals_scored"][-5:]))   if a["goals_scored"]   else 1.0
        h_goals_co5  = float(np.mean(h["goals_conceded"][-5:])) if h["goals_conceded"] else 1.0
        a_goals_co5  = float(np.mean(a["goals_conceded"][-5:])) if a["goals_conceded"] else 1.0

        # Clean sheet rate (last 10)
        h_cs_rate = float(np.mean(h["clean_sheets"][-10:])) if h["clean_sheets"] else 0.25
        a_cs_rate = float(np.mean(a["clean_sheets"][-10:])) if a["clean_sheets"] else 0.25

        # Only store features for training-range matches
        if date.year >= TRAIN_START_YEAR:
            features.append({
                "date":                           date,
                "team_A":                         home,
                "team_B":                         away,
                # Core Elo features
                "elo_team_A":                     elo_a,
                "elo_team_B":                     elo_b,
                "elo_difference":                 elo_a - elo_b,
                # Form features
                "team_A_last_5_win_rate":         h_last5_wr,
                "team_B_last_5_win_rate":         a_last5_wr,
                # Goal scoring (rolling last-10)
                "team_A_avg_goals_scored":        h_avg_scored,
                "team_B_avg_goals_scored":        a_avg_scored,
                "team_A_avg_goals_conceded":      h_avg_conceded,
                "team_B_avg_goals_conceded":      a_avg_conceded,
                # Goal difference
                "team_A_last_10_goal_difference": h_gd10,
                "team_B_last_10_goal_difference": a_gd10,
                # Context
                "neutral_ground":                 neutral,
                "tournament_importance":          get_tournament_importance(tournament),
                "world_cup_experience_A":         wc_exp_home,
                "world_cup_experience_B":         wc_exp_away,
                # Opponent quality
                "avg_opp_elo_A":                  h_avg_opp_elo,
                "avg_opp_elo_B":                  a_avg_opp_elo,
                # Points momentum
                "last_3_pts_A":                   h_last3_pts,
                "last_3_pts_B":                   a_last3_pts,
                "last_10_pts_A":                  h_last10_pts,
                "last_10_pts_B":                  a_last10_pts,
                # Streak
                "unbeaten_streak_A":              h_unbeaten,
                "unbeaten_streak_B":              a_unbeaten,
                # Host
                "host_A":                         h_host,
                "host_B":                         a_host,
                # Confederation
                "same_continent":                 same_conf,
                # Freshness
                "days_since_last_match_A":        h_days,
                "days_since_last_match_B":        a_days,
                # Recent goal form (last 5)
                "goals_scored_last5_A":           h_goals_sc5,
                "goals_scored_last5_B":           a_goals_sc5,
                "goals_conceded_last5_A":         h_goals_co5,
                "goals_conceded_last5_B":         a_goals_co5,
                # Clean sheet rate (new feature)
                "clean_sheet_rate_A":             h_cs_rate,
                "clean_sheet_rate_B":             a_cs_rate,
                # Target
                "target":                         match_result_label(home_score, away_score),
            })

        # ── Update state AFTER recording features ─────────────────────────────
        elo_ratings[home] = elo_a_new
        elo_ratings[away] = elo_b_new

        # Home team history update
        h_pts = 3 if actual_a == 1.0 else (1 if actual_a == 0.5 else 0)
        h["results"].append(1 if actual_a == 1.0 else 0)
        h["points"].append(h_pts)
        h["goals_scored"].append(home_score)
        h["goals_conceded"].append(away_score)
        h["goal_diffs"].append(home_score - away_score)
        h["opponent_elos"].append(elo_b)
        h["last_date"] = date
        h["clean_sheets"].append(1 if away_score == 0 else 0)
        h["unbeaten"] = (h["unbeaten"] + 1) if actual_a >= 0.5 else 0

        # Away team history update
        a_pts = 3 if actual_b == 1.0 else (1 if actual_b == 0.5 else 0)
        a["results"].append(1 if actual_b == 1.0 else 0)
        a["points"].append(a_pts)
        a["goals_scored"].append(away_score)
        a["goals_conceded"].append(home_score)
        a["goal_diffs"].append(away_score - home_score)
        a["opponent_elos"].append(elo_a)
        a["last_date"] = date
        a["clean_sheets"].append(1 if home_score == 0 else 0)
        a["unbeaten"] = (a["unbeaten"] + 1) if actual_b >= 0.5 else 0

    # ── Save outputs ──────────────────────────────────────────────────────────
    logger.info("Saving Elo history...")
    elo_df = pd.DataFrame(elo_history)
    elo_df.to_csv("data/elo_history.csv", index=False)

    logger.info("Saving feature matrix...")
    feat_df = pd.DataFrame(features)
    feat_df.to_csv("data/processed_features.csv", index=False)

    logger.info(
        "Done. Saved %d rows × %d columns to processed_features.csv",
        len(feat_df),
        len(feat_df.columns),
    )
    logger.info(
        "Split sizes: Train(2010-2021)=%d | Val(2022-2023)=%d | Test(2024+)=%d",
        int(feat_df["date"].dt.year.between(2010, 2021).sum()),
        int(feat_df["date"].dt.year.between(2022, 2023).sum()),
        int((feat_df["date"].dt.year >= 2024).sum()),
    )


if __name__ == "__main__":
    process_data()
