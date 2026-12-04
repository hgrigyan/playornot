import numpy as np
import pandas as pd

from playornot.preprocess import (
    add_indices,
    drop_repeat_reviews,
    hour_limits,
    keep_active_players,
    preprocess,
    select_games,
    split_players,
)


def make_reviews(rows):
    """rows: (player, game, liked, hours) or (player, game, liked, hours, date)"""
    rows = [r if len(r) == 5 else (*r, "2022-01-01") for r in rows]
    table = pd.DataFrame(rows, columns=["user_id", "app_id", "is_recommended", "hours", "date"])
    return table.assign(date=pd.to_datetime(table["date"]))


def test_repeat_review_keeps_the_latest_opinion():
    reviews = make_reviews([(1, 10, True, 5, "2022-03-01"), (1, 10, False, 9, "2022-06-01"), (1, 11, True, 5)])
    kept = drop_repeat_reviews(reviews)
    assert len(kept) == 2
    assert not kept.loc[kept["app_id"] == 10, "is_recommended"].item()


def test_select_games_takes_the_most_reviewed_after_exclusions():
    reviews = make_reviews(
        [(p, 10, True, 5) for p in range(5)]      # most reviewed, but software
        + [(p, 11, True, 5) for p in range(4)]
        + [(p, 12, True, 5) for p in range(3)]
        + [(p, 13, True, 5) for p in range(2)]
    )
    assert list(select_games(reviews, n_games=2, excluded={10})) == [11, 12]


def test_select_games_skips_games_nobody_really_plays():
    reviews = make_reviews([(p, 10, True, 0) for p in range(5)] + [(p, 11, True, 5) for p in range(2)])
    assert list(select_games(reviews, n_games=2, excluded=set())) == [11]


def test_active_players_need_enough_reviews():
    reviews = make_reviews([(1, g, True, 5) for g in range(3)] + [(2, g, True, 5) for g in range(2)])
    assert set(keep_active_players(reviews, min_reviews=3)["user_id"]) == {1}


def test_split_gives_every_player_exactly_one_group_in_the_right_sizes():
    players = np.arange(1000)
    split = split_players(players, seed=0)
    assert set(split.index) == set(players) and split.index.is_unique
    assert split.value_counts().to_dict() == {"train": 800, "val": 100, "test": 100}


def test_split_does_not_depend_on_the_order_of_the_players():
    players = np.arange(1000)
    assert split_players(players, seed=0).sort_index().equals(split_players(players[::-1], seed=0).sort_index())


def test_hour_limit_is_twice_the_typical_playtime():
    reviews = make_reviews([(1, 10, True, 10), (2, 10, True, 20), (3, 10, True, 90)])
    assert hour_limits(reviews).to_dict() == {10: 40}


def test_hour_limit_is_never_below_the_two_hour_refund_window():
    reviews = make_reviews([(1, 10, True, 0.5), (2, 10, True, 0.5)])
    assert hour_limits(reviews).to_dict() == {10: 2}


def test_indices_are_gapless_and_games_follow_the_given_order():
    reviews = make_reviews([(70, 500, True, 5), (30, 900, True, 5), (70, 900, True, 5)])
    table = add_indices(reviews, games=[900, 500])
    assert sorted(table["player"].unique()) == [0, 1]
    assert table.loc[table["app_id"] == 900, "game"].eq(0).all()
    assert table.loc[table["app_id"] == 500, "game"].eq(1).all()


def synthetic_reviews(n_players=200, n_games=12):
    rng = np.random.default_rng(1)
    rows = [(p, g, bool(rng.random() < 0.8), float(rng.gamma(2, 20)) + 1) for p in range(n_players) for g in range(n_games)]
    return make_reviews(rows)


def test_changing_test_players_hours_never_changes_the_limits():
    reviews = synthetic_reviews()
    before = preprocess(reviews, excluded=set(), n_games=12, min_reviews=5)
    test_players = before.players.loc[before.players["split"] == "test", "user_id"]
    changed = reviews.copy()
    changed.loc[changed["user_id"].isin(test_players), "hours"] *= 50
    after = preprocess(changed, excluded=set(), n_games=12, min_reviews=5)
    pd.testing.assert_series_equal(
        before.games.set_index("app_id")["hour_limit"].sort_index(), after.games.set_index("app_id")["hour_limit"].sort_index()
    )


def test_result_tables_fit_together():
    out = preprocess(synthetic_reviews(), excluded={3}, n_games=8, min_reviews=5)
    assert len(out.games) == 8 and 3 not in set(out.games["app_id"])
    assert out.reviews["game"].between(0, 7).all()
    assert out.reviews["player"].nunique() == len(out.players)
    assert not out.reviews.duplicated(["player", "game"]).any()
    limit = out.games["hour_limit"].to_numpy()[out.reviews["game"]]
    assert (out.reviews["a_lot"] == (out.reviews["hours"] >= limit)).all()


def test_every_player_still_has_enough_reviews_at_the_end():
    out = preprocess(synthetic_reviews(), excluded=set(), n_games=6, min_reviews=6)
    assert out.reviews["player"].value_counts().min() >= 6
