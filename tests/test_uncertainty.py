import numpy as np
import pytest

from playornot.uncertainty import confidence_and_hits, landed_inside, narrow_and_wide, show_only
from test_autoencoder import clustered, thumbs_matrix


def test_show_only_keeps_k_reviews_with_their_thumbs():
    thumbs = thumbs_matrix([{0: 0, 1: 1, 2: 0, 3: 1}, {4: 1}], 5)
    few = show_only(thumbs, 2, seed=0)
    assert np.diff(few.indptr).tolist() == [2, 1]   # a player with fewer than k keeps all of them
    full = thumbs.toarray()
    for row in range(2):
        for game, thumb in zip(few[row].indices, few[row].data):
            assert game in thumbs[row].indices and thumb == full[row, game]


def test_showing_more_reviews_only_adds_to_the_earlier_ones():
    thumbs = clustered()
    two, four = (show_only(thumbs, k, seed=0) for k in (2, 4))
    for row in range(20):
        assert set(two[row].indices) <= set(four[row].indices)


def test_narrow_and_wide_compare_players_with_equally_many_reviews():
    reviews = np.array([5, 5, 5, 5, 9, 9, 9, 9])
    width = np.array([0.1, 0.2, 0.8, 0.9, 0.01, 0.02, 0.03, 0.04])
    narrow, wide = narrow_and_wide(width, reviews)
    assert sorted(narrow) == [0, 1, 4, 5] and sorted(wide) == [2, 3, 6, 7]


def simulated_clouds(claimed_width_factor):
    """Final spots drawn from each cloud exactly as a perfectly honest model would claim, times a factor."""
    rng = np.random.default_rng(0)
    centre, final_width = rng.normal(size=(20000, 3)), np.full((20000, 3), 0.3)
    width = np.full((20000, 3), 0.5)
    final = centre + rng.normal(size=centre.shape) * np.sqrt(width ** 2 - final_width ** 2)
    return centre, width * claimed_width_factor, final, final_width * claimed_width_factor


def test_honest_clouds_catch_the_final_spot_68_and_95_percent_of_the_time():
    inside = landed_inside(*simulated_clouds(1.0))
    assert inside["within_1"] == pytest.approx(0.683, abs=0.01) and inside["within_2"] == pytest.approx(0.954, abs=0.01)


def test_clouds_that_claim_too_much_catch_it_less_often():
    assert landed_inside(*simulated_clouds(0.5))["within_1"] < 0.45


def test_confidence_is_the_chance_given_to_the_top_games_and_ignores_seen_ones():
    scores = np.log(np.array([[0.5, 0.3, 0.1, 0.1]]))
    seen, hidden = thumbs_matrix([{0: 0}], 4), thumbs_matrix([{1: 0, 3: 0}], 4)
    seen.data[:], hidden.data[:] = 1, 1
    confidence, hits = confidence_and_hits(lambda rows, start: scores, seen, hidden, k=1)
    assert confidence[0] == pytest.approx(0.3 / 0.5)   # game 0 is already known, so 0.5 is left to share
    assert hits[0] == 0.5                              # the top game (1) is one of the two hidden games
