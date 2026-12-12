from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from playornot.hate_play import within_game_auc
from playornot.run_hate_play import MEASURES, examples, gap_range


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


def test_examples_returns_what_it_has_when_there_are_fewer_than_wanted():
    one = sp.csr_matrix((np.array([0, 1], np.float32), np.array([0, 1]), [0, 2]), shape=(1, 3))
    setup = SimpleNamespace(
        players=pd.DataFrame({"split": ["train", "test"]}), games=pd.DataFrame({"title": ["A", "B", "C"], "hour_limit": [2.0, 3.0, 4.0]}),
        reviews=pd.DataFrame({"player": [1], "game": [2], "hours": [9.0]}), player=np.array([0]), game=np.array([2]), hate=np.array([1]),
        group=SimpleNamespace(visible_thumbs=one, hidden_disliked=np.array([1])))
    table = examples(setup, np.array([0.4]))
    assert table[["warned_about", "some_past_likes", "some_past_dislikes"]].values.tolist() == [["C", "A", "B"]]
