import numpy as np
import pandas as pd
import pytest
import torch

from playornot.data import build_group
from playornot.metrics import evaluate_ranking, ranking_per_player
from playornot.questions import (Divisive, NearestThenJump, Pool, Popular, Random, Shrink, answers_after, cloud_size_after, play,
                                 paired_gap, similarity_of_games)
from playornot.vae import VAEModel
from test_autoencoder import clustered, thumbs_matrix


def pool_of(rows, n_games):
    return Pool(thumbs_matrix(rows, n_games))


def asked_games(pool, order):
    return pool.cols[order].tolist()


def test_every_question_is_new_and_about_a_game_the_player_reviewed():
    thumbs = clustered()
    pool = Pool(thumbs)
    order = play(Random(seed=0), pool, steps=6)
    for player in range(thumbs.shape[0]):
        assert sorted(pool.cols[order[player]]) == sorted(thumbs[player].indices)


def test_answers_hold_the_true_thumbs_of_the_first_questions_only():
    pool = pool_of([{0: 1, 1: 0, 2: 1}], 3)
    order = play(Popular(np.array([1, 5, 3])), pool, steps=3)   # asks game 1, then 2, then 0
    assert asked_games(pool, order)[0] == [1, 2, 0]
    two = answers_after(pool, order, 2)
    assert two.indices.tolist() == [1, 2] and two.data.tolist() == [0, 1]


def test_divisive_prefers_a_game_that_splits_opinions_among_equally_known_ones():
    pool = pool_of([{0: 0, 1: 0}], 2)
    assert asked_games(pool, play(Divisive(counts=np.array([100, 100]), dislike_rate=np.array([0.02, 0.5])), pool, 1))[0] == [1]


SIMILAR = np.array([   # games 0, 1, 2 are alike, 3 is a bit like them, 4 is far from everything
    [0.0, 0.9, 0.8, 0.3, 0.1],
    [0.9, 0.0, 0.7, 0.3, 0.1],
    [0.8, 0.7, 0.0, 0.3, 0.1],
    [0.3, 0.3, 0.3, 0.0, 0.1],
    [0.1, 0.1, 0.1, 0.1, 0.0]])
POPULAR = np.array([100, 50, 40, 30, 20])


def test_after_a_like_the_rule_asks_about_the_closest_game():
    pool = pool_of([{0: 0, 1: 0, 2: 0, 3: 0, 4: 0}], 5)
    assert asked_games(pool, play(NearestThenJump(SIMILAR, POPULAR, stay=0.0), pool, 3))[0] == [0, 1, 2]


def test_after_a_dislike_the_rule_jumps_away_from_it():
    pool = pool_of([{0: 1, 1: 0, 2: 0, 3: 0, 4: 0}], 5)
    assert asked_games(pool, play(NearestThenJump(SIMILAR, POPULAR, stay=0.0), pool, 2))[0] == [0, 4]


def test_similar_games_share_players_and_no_game_is_its_own_neighbour():
    visible = clustered()
    visible.data = np.ones_like(visible.data)
    S = similarity_of_games(visible)
    assert np.allclose(np.diag(S), 0) and S[0, 1:10].mean() > S[0, 10:].mean()


@pytest.fixture(scope="module")
def vae():
    return VAEModel(hidden=32, latent=4, hide=0.3, lr=0.01, like_weight=1.0, beta=1.0, epochs=40, batch=64, seed=0, device="cpu").fit(clustered())


def test_imagined_clouds_equal_the_clouds_after_really_hearing_the_answer(vae):
    pool = pool_of([{0: 0, 1: 1, 6: 0}, {10: 1, 11: 0, 16: 1}], 20)
    order = play(Popular(np.arange(20)[::-1]), pool, steps=1)
    asked = np.zeros(len(pool.cols), bool)
    asked[order[:, 0]] = True
    liked, disliked = cloud_size_after(vae, pool, asked)
    for entry in np.flatnonzero(~asked):
        row, game = pool.rows[entry], int(pool.cols[entry])
        first = order[row, 0]
        for size, thumb in ((liked, 0), (disliked, 1)):
            heard = thumbs_matrix([{int(pool.cols[first]): int(pool.disliked[first]), game: thumb}], 20)
            assert size[entry] == pytest.approx(np.log(vae.encode(heard)[1]).sum(), abs=1e-4)


def test_shrink_asks_the_question_expected_to_shrink_the_cloud_most(vae):
    pool = pool_of([{0: 0, 1: 1, 6: 0, 12: 1}], 20)
    asked = np.zeros(4, bool)
    liked, disliked = cloud_size_after(vae, pool, asked)
    chance = vae.score_pairs(answers_after(pool, np.zeros((1, 0), int), 0), pool.rows, pool.cols)
    best = np.argmin(chance * disliked + (1 - chance) * liked)
    assert play(Shrink(vae), pool, 1)[0, 0] == best


def test_ranking_per_player_averages_to_the_shared_score():
    visible, hidden = clustered(), clustered(seed=3)
    for m in (visible, hidden):
        m.data = np.ones_like(m.data)
    score = lambda rows, start: np.tile(np.arange(20.0), (rows.shape[0], 1))
    assert ranking_per_player(score, visible, hidden, k=5)["recall"].mean() == pytest.approx(evaluate_ranking(score, visible, hidden, k=5)["recall"])


def test_paired_gap_finds_a_small_steady_difference_hidden_in_large_player_differences():
    rng = np.random.default_rng(0)
    skill = rng.random(5000)                                  # players differ a lot
    gap = paired_gap(skill + 0.01 + rng.normal(0, 0.02, 5000), skill)
    assert gap["low"] > 0 and gap["gap"] == pytest.approx(0.01, abs=0.002)


def test_groups_can_hide_more_and_drop_players_with_few_reviews():
    reviews = pd.DataFrame({"player": [0] * 20 + [1] * 10, "game": list(range(20)) + list(range(10)), "turn": list(range(20)) + list(range(10)),
                            "liked": True, "a_lot": False, "date": pd.Timestamp("2020-01-01")})
    players = pd.DataFrame({"user_id": [7, 8], "split": ["test", "test"]})
    group = build_group(reviews, players, "test", n_games=20, hidden_share=0.3, min_reviews=20)
    assert group.visible.shape[0] == 1 and group.visible.nnz == 14 and group.hidden.nnz == 6
