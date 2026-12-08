import numpy as np
import pandas as pd

from playornot.data import build_group


def tiny():
    reviews = pd.DataFrame({
        "player": [0] * 10 + [1] * 10,
        "game": list(range(10)) + list(range(10, 20)),
        "turn": list(range(10)) * 2,
        "liked": [True] * 8 + [False] * 2 + [True] * 10,
        "a_lot": [False] * 7 + [True] * 3 + [False] * 10,
        "date": pd.to_datetime(["2020-01-01"]) .repeat(20) + pd.to_timedelta(list(range(0, 100, 10)) * 2, unit="D"),
    })
    players = pd.DataFrame({"user_id": [7, 8], "split": ["val", "train"]})
    return reviews, players


def test_training_players_are_used_whole():
    reviews, players = tiny()
    train = build_group(reviews, players, "train", n_games=20)
    assert train.visible.nnz == 10 and train.hidden is None
    assert set(train.visible.indices) == set(range(10, 20))


def test_other_players_show_the_old_reviews_and_hide_the_latest():
    reviews, players = tiny()
    val = build_group(reviews, players, "val", n_games=20)
    assert set(val.visible.indices) == set(range(8)) and set(val.hidden.indices) == {8, 9}
    assert list(val.hidden_games) == [8, 9] and list(val.hidden_disliked) == [1, 1]
    assert list(val.visible_thumbs.data) == [0] * 8
    assert list(val.visible_a_lot.data) == [0] * 7 + [1] and list(val.hidden_a_lot) == [1, 1]
    assert val.visible_a_lot.indices.tolist() == val.visible.indices.tolist()


def test_ages_count_days_back_from_the_last_visible_review():
    reviews, players = tiny()
    val = build_group(reviews, players, "val", n_games=20)
    # Player 0 reviewed on days 0, 10, ..., 90. Days 80 and 90 are hidden, so the cut-off is day 70.
    assert list(val.visible_age.data) == [70, 60, 50, 40, 30, 20, 10, 0]
    assert val.visible_age.indices.tolist() == val.visible.indices.tolist()


def test_training_players_count_back_from_their_last_review():
    reviews, players = tiny()
    train = build_group(reviews, players, "train", n_games=20)
    assert list(train.visible_age.data) == [90, 80, 70, 60, 50, 40, 30, 20, 10, 0]
