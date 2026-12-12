import numpy as np
import pytest

from playornot.hate_play import within_game_auc
from playornot.run_hate_play import MEASURES, gap_range


def crowd():
    rng = np.random.default_rng(0)
    player, game = np.repeat(np.arange(3000), 4), rng.integers(0, 10, 12000)
    hate = (rng.random(12000) < 0.1).astype(int)
    good = hate + rng.normal(0, 1.0, 12000)
    return player, game, hate, good, rng.normal(0, 1, 12000)


def test_a_model_has_no_lead_over_itself():
    player, game, hate, good, _ = crowd()
    for measure in MEASURES.values():
        assert gap_range(measure, player, game, hate, good, good, draws=20) == {"gap": 0.0, "low": 0.0, "high": 0.0}


def test_a_clearly_better_model_stays_ahead_however_the_players_are_redrawn():
    player, game, hate, good, useless = crowd()
    for measure in MEASURES.values():
        result = gap_range(measure, player, game, hate, good, useless, draws=50)
        assert 0 < result["low"] < result["gap"] < result["high"]


def test_measures_match_the_shared_scoring_code():
    from playornot.metrics import player_weighted_pr_auc
    player, game, hate, good, _ = crowd()
    ones = np.ones(len(player))
    assert MEASURES["pr_auc"](player, game, hate, good, ones) == pytest.approx(player_weighted_pr_auc(player, hate, good))
    assert MEASURES["within_game"](player, game, hate, good, ones) == pytest.approx(within_game_auc(game, hate, good))
