import numpy as np
import pytest
import scipy.sparse as sp
import torch

from playornot.metrics import player_weighted_auc
from playornot.vae import KL_WARMUP_EPOCHS, VAEModel, kl_divergence, kl_scale, vae_input, vae_losses
from test_autoencoder import clustered, thumbs_matrix


def entries(thumbs):
    rows = torch.as_tensor(np.repeat(np.arange(thumbs.shape[0]), np.diff(thumbs.indptr)))
    return rows, torch.as_tensor(thumbs.indices, dtype=torch.long), torch.as_tensor(thumbs.data)


def test_input_has_liked_disliked_and_opinion_unknown_parts():
    thumbs = thumbs_matrix([{0: 0, 1: 1, 2: 0, 3: 1}], 4)
    rows, cols, disliked = entries(thumbs)
    unknown = torch.tensor([False, False, True, True])   # games 2 and 3: played, but we do not know the thumb
    x = vae_input(rows, cols, disliked, unknown, n_rows=1, n_games=4)[0].numpy()[0]
    assert np.allclose(x[:4], [0.5, 0, 0, 0]) and np.allclose(x[4:8], [0, 0.5, 0, 0]) and np.allclose(x[8:12], [0, 0, 0.5, 0.5])
    assert x[12] == pytest.approx(np.log1p(4))


def test_kl_is_zero_for_the_standard_bell_curve_and_grows_away_from_it():
    assert kl_divergence(torch.zeros(1, 3), torch.zeros(1, 3)).item() == pytest.approx(0)
    mu, logvar = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, np.log(4.0)]])
    expected = 0.5 * (1.0 + 0) + 0.5 * (4.0 - 1 - np.log(4.0))
    assert kl_divergence(mu, logvar).item() == pytest.approx(expected)


def test_kl_pressure_starts_at_zero_and_reaches_full_strength():
    w = KL_WARMUP_EPOCHS
    assert kl_scale(0.0) == 0 and kl_scale(w / 2) == pytest.approx(0.5) and kl_scale(w) == 1 and kl_scale(w + 5) == 1


def small_vae(**changes):
    settings = dict(hidden=32, latent=4, hide=0.3, lr=0.01, like_weight=1.0, beta=1.0, epochs=60, batch=64, seed=0,
                    device="cpu", dropout=0.0, weight_decay=0.0)
    return VAEModel(**{**settings, **changes})


def test_fewer_reviews_give_a_wider_cloud():
    model = small_vae().fit(clustered())
    one = thumbs_matrix([{0: 0}] * 20, 20)
    six = thumbs_matrix([{0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 6: 1}] * 20, 20)
    wide, narrow = model.encode(one)[1].mean(0), model.encode(six)[1].mean(0)
    used = narrow < 0.9   # unused dimensions stay at width 1 for everyone, so only the used ones carry information
    assert used.any() and (wide[used] > 1.2 * narrow[used]).all()


def test_vae_recommends_the_players_own_kind_of_game_and_learns_dislikes():
    model = small_vae().fit(clustered())
    newcomers = thumbs_matrix([{0: 0, 1: 0, 6: 1}, {10: 0, 11: 0, 16: 1}], 20)
    scores = model.score(newcomers)
    assert scores[0, 2:10].mean() > scores[0, 10:].mean() + 1 and scores[1, 12:20].mean() > scores[1, :10].mean() + 1
    test = clustered(seed=1)
    player = np.repeat(np.arange(test.shape[0]), np.diff(test.indptr))
    assert player_weighted_auc(player, test.data.astype(int), model.score_pairs(test, player, test.indices)) > 0.9


def test_vae_learns_which_games_are_played_a_lot():
    thumbs = clustered()
    a_lot = thumbs.copy()
    a_lot.data = (thumbs.indices % 2 == 0).astype(np.float32)   # even-numbered games are always played a lot
    model = small_vae().fit(thumbs, a_lot=a_lot)
    player = np.zeros(4, int)
    chance = model.score_a_lot_pairs(thumbs[:1], player, np.array([0, 2, 1, 3]))
    assert chance[:2].min() > chance[2:].max()


def test_predictions_do_not_depend_on_luck():
    model = small_vae(epochs=3).fit(clustered())
    assert np.allclose(model.score(clustered()[:5]), model.score(clustered()[:5]))


def test_same_seed_gives_the_same_model():
    a, b = (small_vae(epochs=3).fit(clustered()).score(clustered()[:5]) for _ in range(2))
    assert np.allclose(a, b)


def test_play_is_scored_on_shown_reviews_and_thumbs_on_all_of_them():
    # One player, 4 reviews. Reviews 2 and 3 were hidden from the input.
    rows, cols = torch.zeros(4, dtype=torch.long), torch.arange(4)
    disliked, a_lot = torch.tensor([1.0, 0, 1, 0]), torch.zeros(4)
    kept = torch.tensor([True, True, False, False])

    def losses(play, dislike):
        return vae_losses(play, dislike, torch.zeros(1, 4), torch.zeros(1, 4), rows, cols, disliked, a_lot, kept)

    play, dislike = torch.zeros(1, 4), torch.zeros(1, 4)
    base = losses(play, dislike)
    hidden_games_changed = losses(play.index_fill(1, torch.tensor([2, 3]), 3.0), dislike.index_fill(1, torch.tensor([2, 3]), 3.0))
    assert hidden_games_changed["play"] > base["play"]   # hidden games are not play targets, so favouring them only costs
    assert hidden_games_changed["thumbs"] != pytest.approx(base["thumbs"])   # hidden thumbs are scored
    shown_play_changed = losses(play.index_fill(1, torch.tensor([0, 1]), 3.0), dislike)
    assert shown_play_changed["play"] < base["play"]                         # shown games are scored for play


def test_a_lot_if_disliked_is_scored_on_disliked_games_only_and_the_other_on_liked_ones():
    # Game 0 was liked, game 1 disliked and hidden from the input. Hidden reviews count here too.
    rows, cols, kept = torch.zeros(2, dtype=torch.long), torch.arange(2), torch.tensor([True, False])
    disliked, a_lot, zero = torch.tensor([0.0, 1.0]), torch.ones(2), torch.zeros(1, 2)

    def a_lot_loss(if_liked, if_disliked):
        return vae_losses(zero, zero, if_liked, if_disliked, rows, cols, disliked, a_lot, kept)["a_lot"]

    at_game = lambda game: zero.index_fill(1, torch.tensor([game]), 5.0)
    base = a_lot_loss(zero, zero)
    assert a_lot_loss(at_game(1), zero) == base and a_lot_loss(zero, at_game(0)) == base   # the answer that does not apply is ignored
    assert a_lot_loss(at_game(0), zero) < base and a_lot_loss(zero, at_game(1)) < base     # the one that applies is scored


def test_hate_play_learns_that_disliking_and_playing_a_lot_go_together():
    thumbs = clustered()
    a_lot = thumbs.copy()   # everyone plays exactly the games they dislike a lot, and no others
    model = small_vae().fit(thumbs, a_lot=a_lot)
    test = clustered(seed=1)
    player = np.repeat(np.arange(test.shape[0]), np.diff(test.indptr))
    dislike, hate = model.score_pairs(test, player, test.indices), model.score_hate_pairs(test, player, test.indices)
    assert np.allclose(hate, dislike, atol=0.05)            # so the chance of hate-play is the chance of a dislike
    assert (hate <= dislike + 1e-6).all()                   # and it can never be higher


def test_untrained_a_lot_answers_are_exactly_the_game_averages():
    thumbs = clustered()
    a_lot = thumbs.copy()
    a_lot.data = ((thumbs.indices + thumbs.data) % 2 == 0).astype(np.float32)
    model = small_vae(epochs=0).fit(thumbs, a_lot=a_lot)
    last = model.net.decoder[-1]
    with torch.no_grad():   # silence the network, so only the built-in averages remain
        last.weight[20:] = 0
        last.bias[20:] = 0
    game = np.arange(20)
    hate = model.score_hate_pairs(thumbs[:1], np.zeros(20, int), game) / model.score_pairs(thumbs[:1], np.zeros(20, int), game)
    bad = thumbs.data > 0.5
    overall = a_lot.data[bad].mean()
    count = np.bincount(thumbs.indices[bad], minlength=20)
    assert np.allclose(hate, (np.bincount(thumbs.indices[bad], a_lot.data[bad], 20) + 20 * overall) / (count + 20), atol=1e-5)


def test_a_lot_labels_must_belong_to_the_same_reviews():
    thumbs = sp.csr_matrix((np.array([0, 1, 0], np.float32), np.array([0, 1, 2]), [0, 2, 3]), shape=(2, 3))
    other = sp.csr_matrix((np.array([1, 0, 1], np.float32), np.array([0, 2, 1]), [0, 2, 3]), shape=(2, 3))
    with pytest.raises(ValueError, match="same reviews"):
        VAEModel(4, 2, 0.2, 0.01, 1.0, 1, device="cpu").fit(thumbs, a_lot=other)


def test_the_vae_refuses_recency_weighting_instead_of_ignoring_it():
    with pytest.raises(ValueError, match="half_life"):
        VAEModel(4, 2, 0.2, 0.01, 1.0, 1, half_life=365.0)
