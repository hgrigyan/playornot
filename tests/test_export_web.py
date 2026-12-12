import numpy as np
import pytest

from playornot.export_web import correct, pickiness, shrink_to_bytes
from test_autoencoder import clustered


def test_weights_survive_being_stored_as_bytes():
    weights = np.random.default_rng(0).normal(size=(50, 30)) * np.logspace(-3, 1, 50)[:, None]   # rows of very different size
    small, scale = shrink_to_bytes(weights)
    assert small.dtype == np.int8
    assert (np.abs(small * scale[:, None] - weights) <= scale[:, None] * 0.51).all()


def test_corrected_chances_match_what_really_happened_and_keep_their_order():
    rng = np.random.default_rng(0)
    promised = rng.random(20000) ** 3
    happened = rng.random(20000) < promised / 2          # promises twice too much
    x, y = correct(promised, happened, points=40)
    assert (np.diff(x) > 0).all() and (np.diff(y) >= 0).all()
    assert np.interp(0.6, x, y) == pytest.approx(0.3, abs=0.05)


def test_pickiness_says_what_share_of_players_dislikes_fewer_games():
    table = pickiness(clustered(), most=4)
    for answers in range(1, 5):
        row = table[answers, :answers + 1]
        assert (np.diff(row) >= 0).all() and 0 <= row[0] <= row[-1] <= 1
