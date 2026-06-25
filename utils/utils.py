"""
utils.py — Shared utility functions for FIFA WC 2026 Prediction Platform.

Contains canonical implementations of helpers used across multiple modules.
Import from here instead of duplicating logic in pages or simulator.
"""
import logging
from typing import Any

import numpy as np
import pandas as pd

from config.config import (
    FLAG_MAP, HOST_TEAMS, DEFAULT_ELO,
    get_continent,
)

logger = logging.getLogger(__name__)


# ── Flag helpers ─────────────────────────────────────────────────────────────

def flag(team_name: str) -> str:
    """Return the flag emoji for a team, or 🏳️ if unknown."""
    return FLAG_MAP.get(team_name, "🏳️")


# ── Feature construction ──────────────────────────────────────────────────────

def build_feature_row(
    team_a: str,
    team_b: str,
    stat_a: dict[str, Any],
    stat_b: dict[str, Any],
    neutral: int = 1,
    tournament_importance: float = 1.0,
) -> dict[str, Any]:
    """
    Build a single feature-row dict for a matchup (team_a vs team_b).

    This is the canonical implementation used by the simulator, match predictor,
    and SHAP explainability page. Keeps feature construction DRY.

    Args:
        team_a: Name of the home/first team.
        team_b: Name of the away/second team.
        stat_a: Stat dictionary for team_a (as returned by load_latest_stats).
        stat_b: Stat dictionary for team_b.
        neutral: 1 if neutral ground, 0 if team_a home.
        tournament_importance: Float 0–1 indicating match importance.

    Returns:
        Dict mapping feature names to values, ready for model inference.
    """
    return {
        "elo_team_A":                     stat_a.get("elo", DEFAULT_ELO),
        "elo_team_B":                     stat_b.get("elo", DEFAULT_ELO),
        "elo_difference":                 stat_a.get("elo", DEFAULT_ELO) - stat_b.get("elo", DEFAULT_ELO),
        "team_A_last_5_win_rate":         stat_a.get("win_rate", 0.5),
        "team_B_last_5_win_rate":         stat_b.get("win_rate", 0.5),
        "team_A_avg_goals_scored":        stat_a.get("avg_scored", 1.0),
        "team_B_avg_goals_scored":        stat_b.get("avg_scored", 1.0),
        "team_A_avg_goals_conceded":      stat_a.get("avg_conceded", 1.0),
        "team_B_avg_goals_conceded":      stat_b.get("avg_conceded", 1.0),
        "team_A_last_10_goal_difference": stat_a.get("gd", 0),
        "team_B_last_10_goal_difference": stat_b.get("gd", 0),
        "neutral_ground":                 neutral,
        "tournament_importance":          tournament_importance,
        "world_cup_experience_A":         stat_a.get("wc_exp", 0),
        "world_cup_experience_B":         stat_b.get("wc_exp", 0),
        "avg_opp_elo_A":                  stat_a.get("avg_opp_elo", DEFAULT_ELO),
        "avg_opp_elo_B":                  stat_b.get("avg_opp_elo", DEFAULT_ELO),
        "last_3_pts_A":                   stat_a.get("last_3_pts", 4.5),
        "last_3_pts_B":                   stat_b.get("last_3_pts", 4.5),
        "last_10_pts_A":                  stat_a.get("last_10_pts", 15.0),
        "last_10_pts_B":                  stat_b.get("last_10_pts", 15.0),
        "unbeaten_streak_A":              stat_a.get("unbeaten", 0),
        "unbeaten_streak_B":              stat_b.get("unbeaten", 0),
        "host_A":                         1 if team_a in HOST_TEAMS else 0,
        "host_B":                         1 if team_b in HOST_TEAMS else 0,
        "same_continent":                 1 if get_continent(team_a) == get_continent(team_b) else 0,
        "days_since_last_match_A":        stat_a.get("days_since", 30),
        "days_since_last_match_B":        stat_b.get("days_since", 30),
        "goals_scored_last5_A":           stat_a.get("goals_sc_last5", 1.0),
        "goals_scored_last5_B":           stat_b.get("goals_sc_last5", 1.0),
        "goals_conceded_last5_A":         stat_a.get("goals_co_last5", 1.0),
        "goals_conceded_last5_B":         stat_b.get("goals_co_last5", 1.0),
        "clean_sheet_rate_A":             stat_a.get("clean_sheet_rate", 0.25),
        "clean_sheet_rate_B":             stat_b.get("clean_sheet_rate", 0.25),
    }


# ── Model inference ───────────────────────────────────────────────────────────

def predict_match_probs(
    team_a: str,
    team_b: str,
    model: Any,
    features_list: list[str],
    stats: dict[str, dict],
    neutral: int = 1,
    tournament_importance: float = 1.0,
) -> tuple[float, float, float]:
    """
    Run a single match prediction through the model.

    Args:
        team_a: First team name.
        team_b: Second team name.
        model: Trained sklearn-compatible classifier.
        features_list: Ordered list of feature column names the model expects.
        stats: Dict mapping team names to their latest stat dicts.
        neutral: 1 for neutral ground.
        tournament_importance: Match importance weight.

    Returns:
        Tuple of (p_loss, p_draw, p_win) from team_a perspective.
    """
    stat_a = stats.get(team_a, {})
    stat_b = stats.get(team_b, {})
    feature_dict = build_feature_row(team_a, team_b, stat_a, stat_b, neutral, tournament_importance)
    X = pd.DataFrame([feature_dict])
    available = [f for f in features_list if f in X.columns]
    X_model = X[available].fillna(0)
    probs = model.predict_proba(X_model)[0]
    classes = list(model.classes_)
    p = {c: pr for c, pr in zip(classes, probs)}
    return (p.get(0, 0.33), p.get(1, 0.34), p.get(2, 0.33))


# ── Elo K-factor ─────────────────────────────────────────────────────────────

def get_elo_k(tournament_name: str) -> int:
    """
    Return the appropriate Elo K-factor for a tournament type.

    World Cup finals use K=60 for larger rating swings.
    Continental tournaments use K=40.
    Qualifiers use K=35.
    Everything else (friendlies) uses K=30.
    """
    name = str(tournament_name).lower()
    if "fifa world cup" in name and "qualification" not in name:
        return 60
    if any(x in name for x in ["copa am", "euro", "african cup", "asian cup", "gold cup", "continental"]):
        return 40
    if "qualification" in name:
        return 35
    return 30


# ── Tournament importance ─────────────────────────────────────────────────────

def get_tournament_importance(tournament_name: str) -> float:
    """
    Return a 0–1 importance weight for a tournament.

    Used as a model feature to reflect that World Cup matches
    are qualitatively different from friendlies.
    """
    name = str(tournament_name).lower()
    if "fifa world cup" in name and "qualification" not in name:
        return 1.0
    if any(x in name for x in ["continental", "copa am", "euro", "african cup", "asian cup", "gold cup"]):
        return 0.8
    if "qualification" in name:
        return 0.6
    return 0.4


# ── Elo calculation ───────────────────────────────────────────────────────────

def expected_score(ra: float, rb: float) -> float:
    """Return the expected score (win probability) for team with rating ra against rb."""
    return 1.0 / (1.0 + 10.0 ** ((rb - ra) / 400.0))


def match_result_label(home_score: int, away_score: int) -> int:
    """
    Map scoreline to outcome label.
    Returns 2 (home win), 1 (draw), or 0 (away win).
    """
    if home_score > away_score:
        return 2
    if home_score == away_score:
        return 1
    return 0


# ── Logging setup ─────────────────────────────────────────────────────────────

def setup_logging(name: str, level: int = logging.INFO) -> logging.Logger:
    """Configure and return a named logger with a standard format."""
    logger_ = logging.getLogger(name)
    if not logger_.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger_.addHandler(handler)
    logger_.setLevel(level)
    return logger_
