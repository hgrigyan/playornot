import numpy as np
import pytest
import scipy.sparse as sp
import torch

from playornot.autoencoder import AutoencoderModel, Reviews, loss_terms, make_input
from playornot.metrics import player_weighted_auc


def thumbs_matrix(rows, n_games):
    """rows: one dict per player, {game: 1 for thumbs down, 0 for thumbs up}"""
    indptr = np.cumsum([0] + [len(r) for r in rows])
    indices = np.array([g for r in rows for g in sorted(r)], dtype=np.int32)
    data = np.array([r[g] for r in rows for g in sorted(r)], dtype=np.float32)
    return sp.csr_matrix((data, indices, indptr), shape=(len(rows), n_games))


def test_input_has_a_liked_half_a_disliked_half_and_the_review_count():
    x = make_input(thumbs_matrix([{0: 0, 2: 1, 3: 0, 4: 0}], 5), hide=0.0).numpy()[0]
    liked, disliked, count = x[:5], x[5:10], x[10]
    assert np.allclose(liked, np.array([1, 0, 0, 1, 1]) / 2)   # each 1 divided by sqrt(4 reviews)
    assert np.allclose(disliked, np.array([0, 0, 1, 0, 0]) / 2)
    assert count == pytest.approx(np.log1p(4))


def test_hiding_removes_about_the_asked_share_of_reviews():
    rows = [{g: 0 for g in range(100)} for _ in range(50)]
    x = make_input(thumbs_matrix(rows, 100), hide=0.3, generator=torch.Generator().manual_seed(0)).numpy()
    shown = (x[:, :200] > 0).sum(1)
    assert 0.65 < shown.mean() / 100 < 0.75
    assert np.allclose(x[:, 200], np.log1p(shown))


def test_thumbs_loss_only_looks_at_games_the_player_reviewed():
    target = thumbs_matrix([{0: 1, 2: 0}], 4)
    play, thumbs = torch.zeros(1, 4), torch.zeros(1, 4)
    before = loss_terms(play, thumbs, target)[1]
    thumbs[0, [1, 3]] = 50.0   # wild guesses for games the player never reviewed
    assert loss_terms(play, thumbs, target)[1] == pytest.approx(before)


def test_play_loss_rewards_putting_the_reviewed_games_first():
    target = thumbs_matrix([{0: 0, 1: 0}], 4)
    good, bad = torch.tensor([[5.0, 5.0, 0, 0]]), torch.tensor([[0, 0, 5.0, 5.0]])
    assert loss_terms(good, torch.zeros(1, 4), target)[0] < loss_terms(bad, torch.zeros(1, 4), target)[0]


def clustered(n_players=200, n_games=20, seed=0):
    """Players 0-99 review games 0-9, the rest review games 10-19. Everyone dislikes games 5-9 and 15-19."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_players):
        side = 0 if p < n_players // 2 else 10
        games = rng.choice(np.arange(side, side + 10), 6, replace=False)
        rows.append({int(g): int((g % 10) >= 5) for g in games})
    return thumbs_matrix(rows, n_games)


def small_model(**changes):
    settings = dict(hidden=32, latent=8, hide=0.3, lr=0.01, like_weight=1.0, epochs=40, batch=64, seed=0, device="cpu", dropout=0.0, weight_decay=0.0)
    return AutoencoderModel(**{**settings, **changes})


def test_autoencoder_recommends_the_players_own_kind_of_game():
    model = small_model().fit(clustered())
    newcomers = thumbs_matrix([{0: 0, 1: 0, 6: 1}, {10: 0, 11: 0, 16: 1}], 20)
    scores = model.score(newcomers)
    assert scores[0, 2:10].min() > scores[0, 10:].max()
    assert scores[1, 12:20].min() > scores[1, :10].max()


def test_autoencoder_learns_which_games_get_disliked():
    model = small_model().fit(clustered())
    test = clustered(seed=1)
    player = np.repeat(np.arange(test.shape[0]), np.diff(test.indptr))
    guesses = model.score_pairs(test, player, test.indices)
    assert player_weighted_auc(player, test.data.astype(int), guesses) > 0.9


def test_same_seed_gives_the_same_model():
    a, b = (small_model(epochs=3).fit(clustered()).score(clustered()[:5]) for _ in range(2))
    assert np.allclose(a, b)


def test_early_stopping_keeps_the_best_epoch():
    marks = iter([0.1, 0.5, 0.3, 0.2, 0.9])   # epoch 2 is best; patience 2 stops after epoch 4
    model = small_model(epochs=5, patience=2).fit(clustered(), check=lambda m: next(marks))
    assert model.epochs_run == 4 and model.best_epoch == 2


def test_gpu_side_batches_match_slicing_the_matrix():
    thumbs = clustered()
    reviews = Reviews(thumbs, "cpu")
    players = torch.tensor([5, 0, 150, 7])
    rows, cols, disliked, weight = reviews.batch(players)
    assert torch.equal(weight, torch.ones(len(rows)))   # no ages given, so every review counts fully
    expected = thumbs[players.numpy()]
    assert torch.equal(rows, torch.as_tensor(np.repeat(np.arange(4), np.diff(expected.indptr))))
    assert torch.equal(cols, torch.as_tensor(expected.indices, dtype=torch.long))
    assert torch.equal(disliked, torch.as_tensor(expected.data))


def averages(train, visible, player, game, game_prior=20, player_prior=5):
    """The plain averages baseline, written out by hand: overall rate, adjusted for the game and for the player."""
    logit = lambda q: np.log(q / (1 - q))
    base = train.data.mean()
    game_rate = (np.bincount(train.indices, train.data, train.shape[1]) + game_prior * base) / (np.bincount(train.indices, minlength=train.shape[1]) + game_prior)
    rows = np.repeat(np.arange(visible.shape[0]), np.diff(visible.indptr))
    player_rate = (np.bincount(rows, visible.data, visible.shape[0]) + player_prior * base) / (np.diff(visible.indptr) + player_prior)
    return 1 / (1 + np.exp(-(logit(game_rate[game]) + logit(player_rate[player]) - logit(base))))


def test_an_untrained_thumbs_correction_gives_exactly_the_averages():
    train = clustered()
    model = small_model(epochs=0).fit(train)
    last = model.net.decoder[-1]
    with torch.no_grad():   # silence the network's thumbs half, so only the built-in averages remain
        last.weight[20:] = 0
        last.bias[20:] = 0
    visible = clustered(seed=1)
    player = np.repeat(np.arange(visible.shape[0]), np.diff(visible.indptr))
    game = visible.indices
    assert np.allclose(model.score_pairs(visible, player, game), averages(train, visible, player, game), atol=1e-5)


def test_dropout_works_in_training_and_switches_off_for_predictions():
    model = small_model(epochs=0, dropout=0.5).fit(clustered())
    x = make_input(clustered()[:4], hide=0.0)
    model.net.train()
    assert not torch.allclose(model.net(x)[0], model.net(x)[0])
    model.net.eval()
    assert torch.allclose(model.net(x)[0], model.net(x)[0])


def test_weight_decay_keeps_the_weights_smaller():
    size = lambda decay: sum(w.norm() ** 2 for w in small_model(epochs=20, weight_decay=decay).fit(clustered()).net.parameters())
    assert size(1.0) < 0.5 * size(0.0)


def test_older_reviews_count_less_and_the_input_keeps_length_one():
    thumbs = thumbs_matrix([{0: 0, 1: 0, 2: 1}], 3)
    ages = thumbs.copy()
    ages.data = np.array([0.0, 365.0, 730.0], np.float32)
    x = make_input(thumbs, hide=0.0, ages=ages, half_life=365.0).numpy()[0]
    liked, disliked = x[:3], x[3:6]
    assert liked[0] == pytest.approx(2 * liked[1]) and liked[1] == pytest.approx(2 * disliked[2])
    assert np.linalg.norm(x[:6]) == pytest.approx(1.0)


def test_no_half_life_gives_the_unweighted_input():
    thumbs = clustered()[:5]
    ages = thumbs.copy()
    ages.data = np.arange(thumbs.nnz, dtype=np.float32) * 100
    assert torch.allclose(make_input(thumbs, 0.0, ages=ages, half_life=np.inf), make_input(thumbs, 0.0))
