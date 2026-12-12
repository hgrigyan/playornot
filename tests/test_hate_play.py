import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from playornot.hate_play import HateAverages, player_draws, within_game_auc
from test_autoencoder import thumbs_matrix


def test_within_game_compares_only_people_who_played_the_same_game():
    # Game 0 is hate-played by almost everyone, game 1 by almost nobody. Knowing only the game is worth nothing here.
    game = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    hate = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    assert roc_auc_score(hate, 1 - game) == 0.75 and within_game_auc(game, hate, 1.0 - game) == 0.5
    personal = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.1, 0.3, 0.4])
    assert within_game_auc(game, hate, personal) == 1.0


def test_within_game_pairs_and_weights_by_hand():
    game, hate, score = np.zeros(4, int), np.array([1, 0, 0, 1]), np.array([0.5, 0.2, 0.5, 0.1])
    # pairs: (0.5 vs 0.2) right, (0.5 vs 0.5) tie = half, (0.1 vs both) wrong -> 1.5 of 4
    assert within_game_auc(game, hate, score) == pytest.approx(1.5 / 4)
    doubled = np.repeat(np.arange(4), [2, 1, 3, 1])
    assert within_game_auc(game, hate, score, np.array([2, 1, 3, 1])) == pytest.approx(within_game_auc(game[doubled], hate[doubled], score[doubled]))


def test_averages_multiply_the_dislike_chance_by_the_games_share_of_a_lot_among_dislikes():
    thumbs = thumbs_matrix([{0: 1, 1: 0}, {0: 1, 1: 1}, {0: 0, 1: 0}, {0: 1}], 2)
    a_lot = thumbs.copy()
    a_lot.data = np.array([1, 1, 0, 1, 1, 0, 0], np.float32)   # game 0: 1 of its 3 haters played a lot. game 1: 1 of 1
    model = HateAverages(game_prior=0.001, player_prior=1e9, a_lot_prior=0.001).fit(thumbs, a_lot)
    stranger = thumbs_matrix([{}], 2)
    chance = model.score_pairs(stranger, np.zeros(2, int), np.array([0, 1]))
    assert chance == pytest.approx([0.75 * 1 / 3, 1 / 3 * 1.0], abs=0.01)


def test_redrawing_players_keeps_all_reviews_of_a_player_together():
    player = np.array([0, 0, 1, 2, 2, 2])
    for weight in player_draws(player, draws=5, seed=0):
        assert weight[0] == weight[1] and weight[3] == weight[4] == weight[5]
        assert weight[[0, 2, 3]].sum() == 3   # three players are drawn, some maybe twice
