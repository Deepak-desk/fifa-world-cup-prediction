"""
tests/test_simulation.py — Unit tests for group stage and knockout simulation logic.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from simulation.simulator import simulate_group_stage, simulate_knockout, _precompute_prob_table


def _make_uniform_prob_table(teams):
    """Create a probability table where every match is 33/33/33 (uniform)."""
    table = {}
    for i, ta in enumerate(teams):
        for j, tb in enumerate(teams):
            if i != j:
                table[(ta, tb)] = np.array([0.33, 0.34, 0.33])
    return table


def _make_stats(teams):
    return {t: {"elo": 1500, "avg_scored": 1.2, "avg_conceded": 1.0} for t in teams}


class TestGroupStage:
    def test_returns_all_groups(self):
        teams_per_group = ["A", "B", "C", "D"]
        groups = {"Group X": teams_per_group}
        stats = _make_stats(teams_per_group)
        prob_table = _make_uniform_prob_table(teams_per_group)
        result = simulate_group_stage(groups, prob_table, stats)
        assert "Group X" in result
        assert len(result["Group X"]) == 4

    def test_each_team_appears_once(self):
        teams = ["TeamA", "TeamB", "TeamC", "TeamD"]
        groups = {"G": teams}
        stats = _make_stats(teams)
        prob_table = _make_uniform_prob_table(teams)
        result = simulate_group_stage(groups, prob_table, stats)
        ranked_teams = [entry["team"] for entry in result["G"]]
        assert sorted(ranked_teams) == sorted(teams)

    def test_multiple_groups(self):
        groups = {
            "Group A": ["A1", "A2", "A3", "A4"],
            "Group B": ["B1", "B2", "B3", "B4"],
        }
        all_teams = [t for g in groups.values() for t in g]
        stats = _make_stats(all_teams)
        prob_table = _make_uniform_prob_table(all_teams)
        result = simulate_group_stage(groups, prob_table, stats)
        assert len(result) == 2

    def test_standings_have_required_keys(self):
        teams = ["T1", "T2", "T3", "T4"]
        groups = {"G": teams}
        stats = _make_stats(teams)
        prob_table = _make_uniform_prob_table(teams)
        result = simulate_group_stage(groups, prob_table, stats)
        for entry in result["G"]:
            assert "team" in entry
            assert "pts" in entry
            assert "gd" in entry
            assert "gf" in entry


class TestKnockout:
    def test_returns_single_winner(self):
        teams = ["T1", "T2", "T3", "T4"]
        prob_table = _make_uniform_prob_table(teams)
        stats = _make_stats(teams)
        winner = simulate_knockout(teams, prob_table, stats)
        assert winner in teams

    def test_winner_from_power_of_two(self):
        """Test 8-team bracket always produces one winner."""
        teams = [f"Team{i}" for i in range(8)]
        prob_table = _make_uniform_prob_table(teams)
        stats = _make_stats(teams)
        winner = simulate_knockout(teams, prob_table, stats)
        assert winner in teams

    def test_deterministic_with_seed(self):
        """Same seed should produce same winner."""
        teams = ["Alpha", "Beta", "Gamma", "Delta"]
        prob_table = _make_uniform_prob_table(teams)
        stats = _make_stats(teams)
        np.random.seed(42)
        winner1 = simulate_knockout(teams, prob_table, stats)
        np.random.seed(42)
        winner2 = simulate_knockout(teams, prob_table, stats)
        assert winner1 == winner2

    def test_dominant_team_wins_more_often(self):
        """A team with 90% win probability should win >> 50% of the time."""
        teams = ["Dominant", "Weak"]
        prob_table = {
            ("Dominant", "Weak"): np.array([0.05, 0.05, 0.90]),
            ("Weak", "Dominant"): np.array([0.90, 0.05, 0.05]),
        }
        stats = _make_stats(teams)
        wins = sum(
            simulate_knockout(teams, prob_table, stats) == "Dominant"
            for _ in range(200)
        )
        assert wins > 130, f"Expected >>130/200 wins for dominant team, got {wins}"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
