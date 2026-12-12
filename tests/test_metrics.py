import numpy as np
import pytest
import scipy.sparse as sp
from sklearn.metrics import average_precision_score, roc_auc_score

from playornot.metrics import evaluate_ranking, player_weighted_auc, player_weighted_pr_auc


def as_matrix(rows, n_games=5):
    """rows: one set of game numbers per player"""
    return sp.csr_matrix([[1.0 if g in row else 0.0 for g in range(n_games)] for row in rows])


def fixed_scores(scores):
    return lambda visible_chunk, start: np.asarray(scores, dtype=float)[start:start + visible_chunk.shape[0]]


def test_perfect_and_useless_players_average_out():
    visible, hidden = as_matrix([{0}, set()]), as_matrix([{1, 3}, {4}])
    scores = [[9, 8, 1, 7, 0], [5, 4, 3, 2, 1]]
    assert evaluate_ranking(fixed_scores(scores), visible, hidden, k=2) == {"recall": 0.5, "ndcg": 0.5}


def test_games_the_player_already_reviewed_are_never_recommended():
    visible, hidden = as_matrix([{0, 1}]), as_matrix([{2}])
    assert evaluate_ranking(fixed_scores([[100, 90, 1, 0, 0]]), visible, hidden, k=1)["recall"] == 1.0


def test_a_hit_in_second_place_counts_less_than_in_first():
    visible, hidden = as_matrix([set()]), as_matrix([{3}])
    result = evaluate_ranking(fixed_scores([[0, 9, 0, 8, 0]]), visible, hidden, k=2)
    assert result["recall"] == 1.0
    assert result["ndcg"] == pytest.approx(1 / np.log2(3))


def test_recall_is_not_punished_for_having_more_hidden_games_than_slots():
    visible, hidden = as_matrix([set()]), as_matrix([{0, 1, 2}])
    assert evaluate_ranking(fixed_scores([[9, 8, 7, 0, 0]]), visible, hidden, k=2)["recall"] == 1.0


def test_results_do_not_depend_on_the_chunk_size():
    rng = np.random.default_rng(0)
    visible = sp.csr_matrix(rng.random((50, 30)) < 0.2, dtype=float)
    hidden = sp.csr_matrix((rng.random((50, 30)) < 0.1) & (visible.toarray() == 0), dtype=float)
    keep = np.asarray(hidden.sum(1)).ravel() > 0
    visible, hidden, scores = visible[keep], hidden[keep], rng.random((keep.sum(), 30))
    small, large = (evaluate_ranking(fixed_scores(scores), visible, hidden, k=5, chunk=c) for c in (7, 1000))
    assert small == pytest.approx(large)


def test_every_player_counts_the_same_in_the_auc():
    # One player has 1 hidden review, the other has 4: weights 1 and 1/4.
    player = np.array([0, 1, 1, 1, 1])
    disliked = np.array([1, 0, 0, 1, 0])
    score = np.array([0.2, 0.9, 0.1, 0.5, 0.3])
    expected = roc_auc_score(disliked, score, sample_weight=[1, 0.25, 0.25, 0.25, 0.25])
    assert player_weighted_auc(player, disliked, score) == pytest.approx(expected)
    assert player_weighted_auc(player, disliked, score) != pytest.approx(roc_auc_score(disliked, score))


def test_pr_auc_counts_every_player_the_same():
    player = np.array([0, 1, 1, 1, 1])
    disliked = np.array([1, 0, 0, 1, 0])
    score = np.array([0.2, 0.9, 0.1, 0.5, 0.3])
    expected = average_precision_score(disliked, score, sample_weight=[1, 0.25, 0.25, 0.25, 0.25])
    assert player_weighted_pr_auc(player, disliked, score) == pytest.approx(expected)


def test_guessing_gives_a_pr_auc_near_the_share_of_dislikes():
    rng = np.random.default_rng(0)
    player = np.repeat(np.arange(2000), 5)
    disliked = rng.random(len(player)) < 0.15
    assert player_weighted_pr_auc(player, disliked, rng.random(len(player))) == pytest.approx(0.15, abs=0.02)
