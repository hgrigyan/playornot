import numpy as np
import pandas as pd

from playornot.data import build_group


def tiny():
    reviews = pd.DataFrame({
        "player": [0] * 10 + [1] * 10,
        "game": list(range(10)) + list(range(10, 20)),
        "turn": list(range(10)) * 2,
        "liked": [True] * 8 + [False] * 2 + [True] * 10,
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
