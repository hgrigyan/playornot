import numpy as np
import pytest
import scipy.sparse as sp
import torch

from playornot.learn_no import MOST_SHOWN, Learner, NoStep, closeness_to_shown, most_no, pick_no, shown_as_list, split_shown
from test_vae import small_vae


def generator():
    return torch.Generator().manual_seed(0)


def test_every_player_keeps_something_shown_and_something_to_guess():
    rows = torch.as_tensor(np.repeat(np.arange(4), [2, 3, 9, 40]))
    for seed in range(20):
        shown = split_shown(rows, 4, torch.Generator().manual_seed(seed))
        count = torch.bincount(rows[shown], minlength=4)
        assert (count >= 1).all() and (count <= torch.tensor([1, 2, 8, MOST_SHOWN])).all()


def test_a_no_is_never_a_game_the_player_reviewed():
    reviewed = torch.zeros(6, 20, dtype=torch.bool)
    reviewed[:, :15] = True   # only 5 games left to say no to
    place, given = pick_no(reviewed, torch.rand(6, 20), torch.full((6,), 8), generator())
    assert (given.sum(1) == 5).all() and (place[given] >= 15).all()


def test_half_of_the_nos_are_close_to_what_was_shown():
    similar = torch.zeros(5, 20)
    similar[3, [4, 7]] = 1.0
    close = closeness_to_shown(torch.tensor([0, 0]), torch.tensor([3, 1]), 1, similar)
    place, given = pick_no(torch.zeros(1, 20, dtype=torch.bool), close, torch.tensor([2]), generator())
    assert sorted(place[given].tolist()) == [4, 7]


def test_without_a_no_or_without_training_the_cloud_stays_put():
    centre, no = torch.randn(3, 2), torch.tensor([[0, 1], [2, 3], [1, 0]])
    log_play = torch.log_softmax(torch.randn(3, 4), 1)
    for surprise in (False, True):
        step = NoStep(torch.zeros(4), 2, surprise)
        assert torch.equal(step(centre, no, torch.ones(3, 2, dtype=torch.bool), log_play), centre)
        torch.nn.init.normal_(step.direction)
        assert torch.equal(step(centre, no, torch.zeros(3, 2, dtype=torch.bool), log_play), centre)
        assert not torch.allclose(step(centre, no, torch.ones(3, 2, dtype=torch.bool), log_play), centre)


def mixed_tastes(players=1500, kind=12):
    """Two kinds of games. Every player has their own mix, so each game they skip says something about that mix."""
    rng = np.random.default_rng(0)
    mix = rng.random((players, 1))
    reviewed = rng.random((players, 2 * kind)) < 0.6 * np.hstack([np.repeat(mix, kind, 1), np.repeat(1 - mix, kind, 1)])
    reviewed[:, 0] |= reviewed.sum(1) < 2
    reviewed[:, kind] |= reviewed.sum(1) < 2
    rows, cols = reviewed.nonzero()
    thumbs = (rng.random(len(cols)) < 0.2).astype(np.float32)
    return sp.csr_matrix((thumbs, cols, np.concatenate([[0], np.cumsum(reviewed.sum(1))])), shape=reviewed.shape)


def test_more_nos_than_in_training_push_no_harder():
    step, centre = NoStep(torch.zeros(1), 2, False), torch.zeros(1, 2)
    torch.nn.init.ones_(step.direction)
    push = lambda n: step(centre, torch.zeros(1, n, dtype=torch.long), torch.ones(1, n, dtype=torch.bool))[0, 0].item()
    assert push(2) == 2 and push(8) == 8 and push(25) == pytest.approx(8)


def test_with_few_known_games_fewer_nos_push_at_full_strength():
    assert most_no(torch.tensor([1, 2, 3, 10]))[:, 0].tolist() == [3, 6, 8, 8]
    step = NoStep(torch.zeros(1), 2, False)
    torch.nn.init.ones_(step.direction)
    moved = step(torch.zeros(2, 2), torch.zeros(2, 8, dtype=torch.long), torch.ones(2, 8, dtype=torch.bool), None, most_no(torch.tensor([1, 5])))
    assert moved[:, 0].tolist() == pytest.approx([3, 8])


@pytest.mark.parametrize("surprise", [False, True])
def test_it_learns_that_a_no_makes_similar_games_less_likely(surprise):
    thumbs, kind = mixed_tastes(), 12
    model = small_vae(epochs=20).fit(thumbs)
    before = {k: v.clone() for k, v in model.net.state_dict().items()}
    learner = Learner(model, np.arange(2 * kind), np.ones((2 * kind, 2 * kind)))   # all equally close: every "no" is random
    step, _ = learner.fit(thumbs, surprise, lr=0.01, weight_decay=0.0, epochs=10, batch=100)
    stranger = learner.centre(torch.tensor([0, 0]), torch.tensor([0, kind]), torch.zeros(2), 1)   # one game of each kind
    share = lambda centre: torch.softmax(learner.play(centre), 1)[0, :kind].sum().item()
    said_no = lambda games: learner.moved(step, stranger, torch.tensor([games]), torch.ones(1, 4, dtype=torch.bool))
    assert share(said_no([1, 2, 3, 4])) < share(stranger) < share(said_no([kind + 1, kind + 2, kind + 3, kind + 4]))
    assert all(torch.equal(v, before[k]) for k, v in model.net.state_dict().items()), "the VAE itself must not change"


def test_the_control_learns_from_shown_games_instead():
    rows, cols, shown = torch.tensor([0, 0, 0, 1, 1]), torch.tensor([4, 2, 9, 7, 5]), torch.tensor([True, False, True, True, False])
    games, given = shown_as_list(rows, cols, shown, 2, most=3)
    assert [sorted(games[i][given[i]].tolist()) for i in range(2)] == [[4, 9], [7]]
