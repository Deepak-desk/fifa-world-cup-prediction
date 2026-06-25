"""
simulator.py — Monte Carlo World Cup 2026 Tournament Simulator.

Simulates 10,000 complete tournaments using ML model probabilities.

Key design decisions
---------------------
- Group stage uses points → goal difference → goals scored tiebreaker (FIFA rules)
- Third-place selection uses the same tiebreaker across all groups (not Elo proxy)
- Knockout bracket is seeded (top teams vs bottom seeds), not randomly shuffled
- Penalty shootouts in knockouts: 55% chance for higher-Elo team
- Precomputes all pairwise match probabilities for speed (vectorized batch call)
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import logging
import pickle
from collections import defaultdict
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm

from config.config import (
    QUALIFIED_TEAMS_48, HOST_TEAMS, DEFAULT_ELO,
    BEST_MODEL_PATH, CALIBRATED_MODEL_PATH, MODEL_FEATURES_PATH,
    CHAMPION_PROBS_PATH,
)
from utils.utils import setup_logging, build_feature_row, get_continent, predict_match_probs

logger = setup_logging(__name__)


def load_latest_stats() -> dict[str, dict]:
    """
    Load the most recent feature values for each qualified team from the processed CSV.

    Looks up each team's most recent match appearance and extracts their
    pre-match features as their "current state".

    Returns:
        Dict mapping team name → stat dict with keys:
        elo, win_rate, avg_scored, avg_conceded, gd, wc_exp, avg_opp_elo,
        last_3_pts, last_10_pts, unbeaten, days_since, goals_sc_last5,
        goals_co_last5, clean_sheet_rate
    """
    try:
        df = pd.read_csv("data/processed_features.csv")
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date", ascending=False)

        latest_stats: dict[str, dict] = {}
        for team in QUALIFIED_TEAMS_48:
            team_data = df[(df["team_A"] == team) | (df["team_B"] == team)]
            if not team_data.empty:
                last = team_data.iloc[0]
                is_a = last["team_A"] == team

                def g(col_a: str, col_b: str, default: Any = 0) -> Any:
                    col = col_a if is_a else col_b
                    return last[col] if col in last.index else default

                latest_stats[team] = {
                    "elo":             g("elo_team_A", "elo_team_B", DEFAULT_ELO),
                    "win_rate":        g("team_A_last_5_win_rate", "team_B_last_5_win_rate", 0.5),
                    "avg_scored":      g("team_A_avg_goals_scored", "team_B_avg_goals_scored", 1.0),
                    "avg_conceded":    g("team_A_avg_goals_conceded", "team_B_avg_goals_conceded", 1.0),
                    "gd":              g("team_A_last_10_goal_difference", "team_B_last_10_goal_difference", 0),
                    "wc_exp":          g("world_cup_experience_A", "world_cup_experience_B", 0),
                    "avg_opp_elo":     g("avg_opp_elo_A", "avg_opp_elo_B", DEFAULT_ELO),
                    "last_3_pts":      g("last_3_pts_A", "last_3_pts_B", 4.5),
                    "last_10_pts":     g("last_10_pts_A", "last_10_pts_B", 15.0),
                    "unbeaten":        g("unbeaten_streak_A", "unbeaten_streak_B", 0),
                    "days_since":      g("days_since_last_match_A", "days_since_last_match_B", 30),
                    "goals_sc_last5":  g("goals_scored_last5_A", "goals_scored_last5_B", 1.0),
                    "goals_co_last5":  g("goals_conceded_last5_A", "goals_conceded_last5_B", 1.0),
                    "clean_sheet_rate": g("clean_sheet_rate_A", "clean_sheet_rate_B", 0.25),
                }
            else:
                logger.warning("No match data found for team: %s — using defaults", team)
                latest_stats[team] = {
                    "elo": DEFAULT_ELO, "win_rate": 0.5, "avg_scored": 1.0,
                    "avg_conceded": 1.0, "gd": 0, "wc_exp": 0,
                    "avg_opp_elo": DEFAULT_ELO, "last_3_pts": 4.5,
                    "last_10_pts": 15.0, "unbeaten": 0, "days_since": 30,
                    "goals_sc_last5": 1.0, "goals_co_last5": 1.0,
                    "clean_sheet_rate": 0.25,
                }

        return latest_stats

    except Exception as exc:
        logger.error("Failed to load stats: %s — using defaults for all teams", exc)
        return {
            team: {
                "elo": DEFAULT_ELO, "win_rate": 0.5, "avg_scored": 1.0,
                "avg_conceded": 1.0, "gd": 0, "wc_exp": 0,
                "avg_opp_elo": DEFAULT_ELO, "last_3_pts": 4.5,
                "last_10_pts": 15.0, "unbeaten": 0, "days_since": 30,
                "goals_sc_last5": 1.0, "goals_co_last5": 1.0,
                "clean_sheet_rate": 0.25,
            }
            for team in QUALIFIED_TEAMS_48
        }


def _precompute_prob_table(
    teams: list[str],
    model: Any,
    features_list: list[str],
    stats: dict[str, dict],
) -> dict[tuple[str, str], np.ndarray]:
    """
    Vectorised batch computation of all pairwise match probabilities.

    Returns:
        Dict mapping (team_a, team_b) → np.array([p_loss, p_draw, p_win]).
    """
    rows = []
    pairs = []
    for i, ta in enumerate(teams):
        for j, tb in enumerate(teams):
            if i != j:
                rows.append(build_feature_row(ta, tb, stats[ta], stats[tb]))
                pairs.append((ta, tb))

    X_batch = pd.DataFrame(rows)
    available = [f for f in features_list if f in X_batch.columns]
    X_model = X_batch[available].fillna(0.0)
    all_probs = model.predict_proba(X_model)
    classes = list(model.classes_)

    prob_table: dict[tuple[str, str], np.ndarray] = {}
    for (ta, tb), prob_row in zip(pairs, all_probs):
        p = {c: pr for c, pr in zip(classes, prob_row)}
        prob_table[(ta, tb)] = np.array(
            [p.get(0, 0.33), p.get(1, 0.34), p.get(2, 0.33)], dtype=float
        )

    return prob_table


def _simulate_group_match(
    ta: str,
    tb: str,
    prob_table: dict[tuple[str, str], np.ndarray],
) -> int:
    """
    Simulate one group stage match.

    Returns:
        2 = team_a wins, 1 = draw, 0 = team_b wins
    """
    probs = prob_table.get((ta, tb), np.array([0.33, 0.34, 0.33])).copy()
    probs = np.clip(probs, 0, None)
    probs /= probs.sum()
    return int(np.random.choice(3, p=probs))


def simulate_group_stage(
    groups: dict[str, list[str]],
    prob_table: dict[tuple[str, str], np.ndarray],
    stats: dict[str, dict],
) -> dict[str, list[dict]]:
    """
    Simulate all groups, returning ranked standings per group.

    Tiebreaker order: Points → Goal Difference → Goals Scored (FIFA 2026 rules).

    Args:
        groups: Dict of group name → list of team names (4 per group).
        prob_table: Precomputed pairwise probabilities.
        stats: Team stat dicts (used for goal simulation).

    Returns:
        Dict of group name → list of dicts with team stats, sorted by rank.
    """
    group_standings: dict[str, list[dict]] = {}

    for group_name, teams in groups.items():
        pts:    dict[str, int] = {t: 0 for t in teams}
        gd:     dict[str, int] = {t: 0 for t in teams}
        gf:     dict[str, int] = {t: 0 for t in teams}  # goals for

        for i in range(len(teams)):
            for j in range(i + 1, len(teams)):
                ta, tb = teams[i], teams[j]
                outcome = _simulate_group_match(ta, tb, prob_table)

                # Simulate a Poisson scoreline for goal difference tracking
                lambda_a = max(0.5, stats[ta].get("avg_scored", 1.2))
                lambda_b = max(0.5, stats[tb].get("avg_scored", 1.0))
                goals_a = np.random.poisson(lambda_a)
                goals_b = np.random.poisson(lambda_b)

                # Override with consistent outcome
                if outcome == 2:      # team_a wins
                    if goals_a <= goals_b:
                        goals_a = goals_b + 1
                    pts[ta] += 3
                elif outcome == 1:    # draw
                    goals_a = goals_b = min(goals_a, goals_b)
                    pts[ta] += 1
                    pts[tb] += 1
                else:                 # team_b wins
                    if goals_b <= goals_a:
                        goals_b = goals_a + 1
                    pts[tb] += 3

                gf[ta]  += goals_a
                gf[tb]  += goals_b
                gd[ta]  += goals_a - goals_b
                gd[tb]  += goals_b - goals_a

        # Sort by points → GD → goals for (FIFA tiebreaker)
        ranked = sorted(teams, key=lambda t: (pts[t], gd[t], gf[t]), reverse=True)
        group_standings[group_name] = [
            {"team": t, "pts": pts[t], "gd": gd[t], "gf": gf[t], "group": group_name}
            for t in ranked
        ]

    return group_standings


def _knockout_winner(
    ta: str,
    tb: str,
    prob_table: dict[tuple[str, str], np.ndarray],
    stats: dict[str, dict],
) -> str:
    """
    Simulate a knockout match (no draw allowed). Draw → penalty shootout.

    Penalty shootout: slightly favours higher-Elo team (55% vs 45%).

    Returns:
        Winner team name.
    """
    probs = prob_table.get((ta, tb), np.array([0.33, 0.34, 0.33])).copy()
    probs = np.clip(probs, 0, None)
    probs /= probs.sum()
    outcome = int(np.random.choice(3, p=probs))

    if outcome == 2:
        return ta
    if outcome == 0:
        return tb

    # Draw → penalty shootout
    elo_a = stats.get(ta, {}).get("elo", DEFAULT_ELO)
    elo_b = stats.get(tb, {}).get("elo", DEFAULT_ELO)
    elo_diff = elo_a - elo_b
    # Slight Elo advantage: 55% to higher-rated team
    p_a = 0.5 + np.clip(elo_diff / 2000.0, -0.05, 0.05)
    return ta if np.random.random() < p_a else tb


def simulate_knockout(
    teams: list[str],
    prob_table: dict[tuple[str, str], np.ndarray],
    stats: dict[str, dict],
) -> str:
    """
    Simulate the full knockout bracket from the given list of teams.

    Teams are paired as [0 vs 1, 2 vs 3, 4 vs 5, ...] (seeded bracket).

    Args:
        teams: Ordered list of teams advancing to this round.
        prob_table: Precomputed pairwise probabilities.
        stats: Team stat dicts for Elo-based penalty tiebreaker.

    Returns:
        Name of the tournament champion.
    """
    current_round = teams[:]
    while len(current_round) > 1:
        next_round = []
        for i in range(0, len(current_round) - 1, 2):
            ta, tb = current_round[i], current_round[i + 1]
            winner = _knockout_winner(ta, tb, prob_table, stats)
            next_round.append(winner)
        # Handle odd team count edge case (shouldn't happen in normal bracket)
        if len(current_round) % 2 == 1:
            next_round.append(current_round[-1])
        current_round = next_round
    return current_round[0]


def run_simulation(n_simulations: int = 10000) -> None:
    """
    Run n_simulations Monte Carlo tournaments and save champion probabilities.

    Uses the calibrated model if available, falling back to the raw best model.
    Groups are seeded by Elo (top 12 as group leaders, etc.)
    Third-place selection uses FIFA points/GD/GF tiebreakers.

    Args:
        n_simulations: Number of Monte Carlo runs.
    """
    # Load model — prefer calibrated
    try:
        with open(CALIBRATED_MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        logger.info("Loaded calibrated model from %s", CALIBRATED_MODEL_PATH)
    except FileNotFoundError:
        logger.warning("Calibrated model not found, falling back to raw model")
        try:
            with open(BEST_MODEL_PATH, "rb") as f:
                model = pickle.load(f)
        except FileNotFoundError:
            logger.error("No model found. Run model_training.py first.")
            return

    with open(MODEL_FEATURES_PATH, "rb") as f:
        features_list = pickle.load(f)

    stats = load_latest_stats()

    # Seed by Elo for realistic groups
    sorted_by_elo = sorted(QUALIFIED_TEAMS_48, key=lambda x: stats[x]["elo"], reverse=True)

    # 12 groups of 4 (pot-based seeding: top 12 = Pot 1, etc.)
    groups = {f"Group {chr(65 + i)}": [] for i in range(12)}
    for i in range(12):
        groups[f"Group {chr(65 + i)}"].extend([
            sorted_by_elo[i],
            sorted_by_elo[12 + i],
            sorted_by_elo[24 + i],
            sorted_by_elo[36 + i],
        ])

    logger.info("Pre-computing all pairwise match probabilities...")
    prob_table = _precompute_prob_table(QUALIFIED_TEAMS_48, model, features_list, stats)
    logger.info("Done. %d match pairs cached.", len(prob_table))

    champions: dict[str, int] = defaultdict(int)

    logger.info("Running %d Monte Carlo simulations...", n_simulations)
    for _ in tqdm(range(n_simulations), desc="Simulating"):
        standings = simulate_group_stage(groups, prob_table, stats)

        # Top 2 from each group (24 teams)
        advancing: list[str] = []
        all_third: list[dict] = []

        for g_name, g_standings in standings.items():
            advancing.append(g_standings[0]["team"])
            advancing.append(g_standings[1]["team"])
            if len(g_standings) > 2:
                all_third.append(g_standings[2])

        # Best 8 third-place teams by FIFA tiebreaker (pts → gd → gf)
        all_third.sort(key=lambda x: (x["pts"], x["gd"], x["gf"]), reverse=True)
        best_third = [x["team"] for x in all_third[:8]]
        advancing.extend(best_third)

        # Seeded bracket: top-24 by Elo vs bottom-8 (roughly)
        advancing.sort(key=lambda t: stats[t]["elo"], reverse=True)

        winner = simulate_knockout(advancing, prob_table, stats)
        champions[winner] += 1

    # Save champion probabilities
    results = [
        {"Team": t, "Probability (%)": (c / n_simulations) * 100}
        for t, c in champions.items()
    ]
    res_df = pd.DataFrame(results).sort_values("Probability (%)", ascending=False).reset_index(drop=True)
    res_df.to_csv(CHAMPION_PROBS_PATH, index=False)

    logger.info("Simulation complete. Saved to %s", CHAMPION_PROBS_PATH)
    logger.info("Top 10:\n%s", res_df.head(10).to_string(index=False))
    logger.info("Probability sum: %.2f%%", res_df["Probability (%)"].sum())


if __name__ == "__main__":
    run_simulation(10000)
