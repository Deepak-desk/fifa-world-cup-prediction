"""
tests/test_features.py — Unit tests for feature construction and config lookups.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import get_continent, HOST_TEAMS, QUALIFIED_TEAMS_48
from utils.utils import build_feature_row, flag


class TestGetContinent:
    def test_europe(self):
        assert get_continent("France") == "Europe"
        assert get_continent("Germany") == "Europe"
        assert get_continent("Spain") == "Europe"

    def test_south_america(self):
        assert get_continent("Brazil") == "South America"
        assert get_continent("Argentina") == "South America"

    def test_north_america(self):
        assert get_continent("United States") == "North America"
        assert get_continent("Mexico") == "North America"
        assert get_continent("Canada") == "North America"

    def test_africa(self):
        assert get_continent("Morocco") == "Africa"
        assert get_continent("Senegal") == "Africa"

    def test_asia(self):
        assert get_continent("Japan") == "Asia/Oceania"
        assert get_continent("South Korea") == "Asia/Oceania"

    def test_unknown_team(self):
        assert get_continent("Atlantis FC") == "Other"


class TestHostTeams:
    def test_host_teams_correct(self):
        assert "United States" in HOST_TEAMS
        assert "Canada" in HOST_TEAMS
        assert "Mexico" in HOST_TEAMS

    def test_non_host_not_included(self):
        assert "France" not in HOST_TEAMS
        assert "Brazil" not in HOST_TEAMS


class TestQualifiedTeams:
    def test_48_teams(self):
        assert len(QUALIFIED_TEAMS_48) == 48

    def test_major_teams_present(self):
        for team in ["Argentina", "France", "Brazil", "Germany", "Spain"]:
            assert team in QUALIFIED_TEAMS_48


class TestBuildFeatureRow:
    def _default_stat(self):
        return {
            "elo": 1500, "win_rate": 0.5, "avg_scored": 1.2, "avg_conceded": 1.0,
            "gd": 0, "wc_exp": 5, "avg_opp_elo": 1500, "last_3_pts": 4.5,
            "last_10_pts": 15.0, "unbeaten": 3, "days_since": 30,
            "goals_sc_last5": 1.2, "goals_co_last5": 1.0, "clean_sheet_rate": 0.3,
        }

    def test_elo_difference(self):
        sa = self._default_stat()
        sb = self._default_stat()
        sa["elo"] = 1700
        sb["elo"] = 1500
        row = build_feature_row("France", "England", sa, sb)
        assert row["elo_difference"] == 200

    def test_host_flag_a(self):
        sa = self._default_stat()
        sb = self._default_stat()
        row = build_feature_row("United States", "France", sa, sb)
        assert row["host_A"] == 1
        assert row["host_B"] == 0

    def test_host_flag_b(self):
        sa = self._default_stat()
        sb = self._default_stat()
        row = build_feature_row("France", "Mexico", sa, sb)
        assert row["host_A"] == 0
        assert row["host_B"] == 1

    def test_same_continent_europe(self):
        sa = self._default_stat()
        sb = self._default_stat()
        row = build_feature_row("France", "Germany", sa, sb)
        assert row["same_continent"] == 1

    def test_different_continent(self):
        sa = self._default_stat()
        sb = self._default_stat()
        row = build_feature_row("France", "Brazil", sa, sb)
        assert row["same_continent"] == 0

    def test_required_features_present(self):
        sa = self._default_stat()
        sb = self._default_stat()
        row = build_feature_row("Spain", "Argentina", sa, sb)
        required = [
            "elo_team_A", "elo_team_B", "elo_difference",
            "team_A_last_5_win_rate", "team_B_last_5_win_rate",
            "neutral_ground", "tournament_importance",
            "host_A", "host_B", "same_continent",
            "clean_sheet_rate_A", "clean_sheet_rate_B",
        ]
        for feat in required:
            assert feat in row, f"Missing feature: {feat}"


class TestFlagLookup:
    def test_known_flag(self):
        assert flag("France") == "🇫🇷"
        assert flag("Brazil") == "🇧🇷"

    def test_unknown_team_default(self):
        assert flag("Atlantis FC") == "🏳️"


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
