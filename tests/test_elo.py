"""
tests/test_elo.py — Unit tests for Elo rating calculation and K-factor selection.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.utils import expected_score, get_elo_k, match_result_label


class TestExpectedScore:
    def test_equal_teams(self):
        """Equal Elo ratings should give exactly 0.5 expected score."""
        assert expected_score(1500, 1500) == 0.5

    def test_higher_rated_favoured(self):
        """Higher-rated team should have expected score > 0.5."""
        assert expected_score(1600, 1400) > 0.5

    def test_lower_rated_underdog(self):
        """Lower-rated team should have expected score < 0.5."""
        assert expected_score(1400, 1600) < 0.5

    def test_symmetry(self):
        """Expected scores for two teams should sum to 1."""
        e_a = expected_score(1650, 1450)
        e_b = expected_score(1450, 1650)
        assert abs(e_a + e_b - 1.0) < 1e-9

    def test_boundary_400_points(self):
        """A 400-point difference should give ~91% expected score."""
        e = expected_score(1900, 1500)
        assert abs(e - (1 / (1 + 10 ** (-400 / 400)))) < 1e-9


class TestEloKFactor:
    def test_world_cup_k60(self):
        assert get_elo_k("FIFA World Cup") == 60

    def test_world_cup_final_k60(self):
        assert get_elo_k("FIFA World Cup 2026") == 60

    def test_world_cup_qualification_k35(self):
        assert get_elo_k("FIFA World Cup Qualification") == 35

    def test_euros_k40(self):
        assert get_elo_k("UEFA Euro Championship") == 40

    def test_copa_america_k40(self):
        assert get_elo_k("Copa América 2024") == 40

    def test_afcon_k40(self):
        assert get_elo_k("African Cup of Nations") == 40

    def test_friendly_k30(self):
        assert get_elo_k("Friendly") == 30

    def test_unknown_k30(self):
        assert get_elo_k("Some Random Tournament") == 30


class TestMatchResultLabel:
    def test_home_win(self):
        assert match_result_label(2, 0) == 2

    def test_away_win(self):
        assert match_result_label(0, 1) == 0

    def test_draw(self):
        assert match_result_label(1, 1) == 1

    def test_high_score_home_win(self):
        assert match_result_label(5, 3) == 2

    def test_zero_zero_draw(self):
        assert match_result_label(0, 0) == 1


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
