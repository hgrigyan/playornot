import numpy as np
import pytest
import scipy.sparse as sp

from playornot.baselines import EASE, ImplicitALS, ItemKNN, Popularity, ThumbsMF, solve_rows


def clustered_players(n_players=120, n_games=20, seed=0):
    """Players 0-59 review games 0-9, players 60-119 review games 10-19 (with a little noise)."""
    rng = np.random.default_rng(seed)
    first = np.arange(n_players)[:, None] < n_players // 2
    left = np.arange(n_games)[None, :] < n_games // 2
    chance = np.where(first == left, 0.5, 0.03)
    return sp.csr_matrix(rng.random((n_players, n_games)) < chance, dtype=np.float32)


def test_popularity_ranks_the_most_reviewed_games_first():
    X = sp.csr_matrix(np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1]], dtype=np.float32))
    scores = Popularity().fit(X).score(X[:1])
    assert list(np.argsort(-scores[0])) == [0, 1, 2]


def test_ease_equals_one_ridge_regression_per_game():
    X = clustered_players(30, 6).toarray().astype(float)
    B = EASE(reg=3.0).fit(sp.csr_matrix(X)).weights
    assert np.allclose(np.diag(B), 0)
    for j in range(6):
        others = np.delete(np.arange(6), j)
        ridge = np.linalg.solve(X[:, others].T @ X[:, others] + 3.0 * np.eye(5), X[:, others].T @ X[:, j])
        assert np.allclose(B[others, j], ridge)


def test_knn_keeps_only_the_closest_neighbours_and_never_itself():
    model = ItemKNN(neighbours=3, shrink=0).fit(clustered_players())
    S = model.similarity.toarray()
    assert np.allclose(np.diag(S), 0)
    assert ((S > 0).sum(0) <= 3).all()


def test_knn_shrink_distrusts_overlaps_based_on_few_players():
    X = sp.csr_matrix(np.array([[1, 1, 0], [0, 0, 1], [0, 0, 1]] + [[1, 0, 1]] * 10, dtype=np.float32))
    plain, shrunk = (ItemKNN(neighbours=2, shrink=s).fit(X).similarity.toarray() for s in (0, 50))
    # Games 0 and 1 share only one player. Shrinking should cut that link much more than 0 and 2.
    assert shrunk[0, 1] / plain[0, 1] < shrunk[0, 2] / plain[0, 2]


def test_the_row_solver_gives_the_exact_answer():
    rng = np.random.default_rng(0)
    X = sp.csr_matrix(rng.random((40, 15)) < 0.3, dtype=np.float32)
    Y = rng.normal(size=(15, 4)).astype(np.float32)
    base = (Y.T @ Y + 2 * np.eye(4)).astype(np.float32)
    weights, targets = np.full(X.nnz, 3.0, np.float32), np.full(X.nnz, 4.0, np.float32)
    found = solve_rows(X.indptr, X.indices, weights, targets, Y, base, steps=20)
    for u in range(40):
        Yu = Y[X[u].indices]
        exact = np.linalg.solve(base + 3.0 * Yu.T @ Yu, 4.0 * Yu.sum(0))
        assert np.allclose(found[u], exact, atol=1e-3)


@pytest.mark.parametrize("model", [ItemKNN(neighbours=9, shrink=0), EASE(reg=100.0), ImplicitALS(factors=4, iterations=8, seed=0)])
def test_models_recommend_the_players_own_kind_of_game(model):
    X = clustered_players()
    model.fit(X)
    newcomers = sp.csr_matrix(np.array([[1, 1, 1] + [0] * 17, [0] * 10 + [1, 1, 1] + [0] * 7], dtype=np.float32))
    scores = model.score(newcomers)
    assert scores[0, 3:10].min() > scores[0, 10:].max()
    assert scores[1, 13:20].min() > scores[1, :10].max()


def thumbs(n_players=200, n_games=20, seed=0):
    """Everyone reviews everything. First-half players dislike the second-half games, and the other way round."""
    rng = np.random.default_rng(seed)
    first = np.arange(n_players)[:, None] < n_players // 2
    left = np.arange(n_games)[None, :] < n_games // 2
    disliked = rng.random((n_players, n_games)) < np.where(first == left, 0.05, 0.7)
    return sp.csr_matrix(np.where(disliked, 1.0, 0.0).astype(np.float32) + 1e-9)


def test_thumbs_without_factors_learns_how_critical_each_game_is():
    # Game g is disliked by about g * 4% of players, so the games are clearly ordered.
    rng = np.random.default_rng(0)
    disliked = rng.random((300, 20)) < np.linspace(0.02, 0.78, 20)
    R = sp.csr_matrix(np.where(disliked, 1.0, 0.0).astype(np.float32) + 1e-9)
    R.data = np.round(R.data)
    model = ThumbsMF(factors=0, reg=1.0, iterations=5, seed=0).fit(R)
    rate = np.asarray(R.sum(0)).ravel()
    assert np.corrcoef(model.game_bias, rate)[0, 1] > 0.99
    scores = model.score_pairs(R[:1], np.array([0, 0]), np.array([19, 0]))
    assert scores[0] > scores[1]


def test_thumbs_with_factors_learns_that_taste_matters():
    R = thumbs()
    R.data = np.round(R.data)
    newcomer = sp.csr_matrix(np.array([[0.0] * 10 + [1.0] * 10]) + 1e-9)
    newcomer.data = np.round(newcomer.data)
    games = np.array([0, 15])
    flat, taste = (ThumbsMF(factors=f, reg=1.0, iterations=10, seed=0).fit(R) for f in (0, 2))
    gap = lambda m: m.score_pairs(newcomer, np.zeros(2, int), games) @ np.array([-1, 1])
    assert gap(taste) > gap(flat) + 0.3


@pytest.mark.parametrize("alpha", [1.0, 20.0])
def test_new_player_vector_matches_the_exact_formula(alpha):
    rng = np.random.default_rng(0)
    model = ImplicitALS(factors=3, reg=0.5, alpha=alpha, fold_steps=20)
    model.games = rng.normal(size=(8, 3)).astype(np.float32)
    model.fit_gram()
    player = sp.csr_matrix(np.array([[1, 0, 1, 1, 0, 0, 0, 1]], dtype=np.float32))
    Y, Yu = model.games.astype(float), model.games[[0, 2, 3, 7]].astype(float)
    exact = np.linalg.solve(Y.T @ Y + 0.5 * np.eye(3) + alpha * Yu.T @ Yu, (1 + alpha) * Yu.sum(0))
    assert np.allclose(model.score(player)[0], exact @ Y.T, atol=1e-3)


def test_thumbs_player_effect_is_the_shrunk_average_after_the_game_effects():
    rng = np.random.default_rng(0)
    R = sp.csr_matrix(np.where(rng.random((100, 10)) < np.linspace(0.1, 0.6, 10), 1.0, 0.0).astype(np.float32) + 1e-9)
    R.data = np.round(R.data)
    model = ThumbsMF(factors=0, reg=4.0, iterations=5, fold_steps=10).fit(R)
    newcomer = sp.csr_matrix(np.array([[1, 1, 0, 0, 1, 0]], dtype=np.float32) + 1e-9)
    newcomer.data = np.round(newcomer.data)
    games = np.arange(6)
    effect = model.score_pairs(newcomer, np.zeros(6, int), games) - model.average - model.game_bias[games]
    expected = (newcomer.data - model.average - model.game_bias[games]).sum() / (6 + 4.0)
    assert np.allclose(effect, expected, atol=1e-4)
