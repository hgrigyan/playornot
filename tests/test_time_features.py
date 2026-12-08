import numpy as np
import pandas as pd
import pytest

from playornot.time_features import Trend, recency_weights, trend_from


def test_a_review_counts_half_as_much_after_each_half_life():
    weights = recency_weights(np.array([0.0, 100.0, 200.0]), half_life=100.0)
    assert np.allclose(weights, [1.0, 0.5, 0.25])


def test_an_endless_half_life_means_no_weighting():
    assert np.allclose(recency_weights(np.array([0.0, 5000.0]), half_life=np.inf), 1.0)


def test_trend_counts_only_reviews_in_the_window_before_the_cut_off_day():
    trend = Trend(days=np.array([5, 5, 9, 10, 20]), games=np.zeros(5, int), n_games=2)
    assert trend.counts(np.array([10, 6]), window=5)[:, 0].tolist() == [3, 2]
    assert trend.counts(np.array([10]), window=1)[0, 0] == 1    # only day 9: the cut-off day itself never counts
    assert trend.counts(np.array([10]), window=5)[0, 1] == 0    # nobody reviewed game 1


def test_trend_boost_adds_strength_times_log_of_recent_reviews():
    trend = Trend(days=np.array([1, 2, 3]), games=np.array([0, 0, 1]), n_games=2)
    boosted = trend.boost(np.zeros((1, 2)), cutoff_days=np.array([4]), window=10, strength=2.0)
    assert np.allclose(boosted, [[2 * np.log1p(2), 2 * np.log1p(1)]])


def test_trend_comes_from_training_players_only():
    reviews = pd.DataFrame({"player": [0, 1, 2], "game": [0, 0, 0], "date": pd.to_datetime(["2020-01-01"] * 3)})
    players = pd.DataFrame({"split": ["train", "val", "test"]})
    moved = reviews.assign(date=pd.to_datetime(["2020-01-01", "2010-06-01", "2010-06-01"]))
    a, b = (trend_from(r, players, n_games=1) for r in (reviews, moved))
    cut_off = np.array([trend_from(reviews, players, 1).day("2020-01-02")])
    assert a.counts(cut_off, window=1000)[0, 0] == 1 and b.counts(cut_off, window=1000)[0, 0] == 1
