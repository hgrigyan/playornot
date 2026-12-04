import numpy as np
import pandas as pd

from playornot.preprocess import (
    add_indices,
    add_turns,
    drop_repeat_reviews,
    hide_reviews,
    hour_limits,
    keep_active_players,
    main,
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


def test_story_game_needs_twice_the_typical_playtime():
    # Everyone finishes in about 10 hours, so the top 25% (12 hours) is nothing special.
    reviews = make_reviews([(p, 10, True, h) for p, h in enumerate([10, 10, 11, 12, 12])])
    assert hour_limits(reviews).to_dict() == {10: 22}


def test_online_game_needs_to_be_in_the_top_quarter():
    # Playtimes are so spread out that twice the typical time (20 hours) is still common.
    reviews = make_reviews([(p, 10, True, h) for p, h in enumerate([1, 2, 10, 100, 200])])
    assert hour_limits(reviews).to_dict() == {10: 100}


def test_hour_limit_is_never_below_the_two_hour_refund_window():
    reviews = make_reviews([(1, 10, True, 0.5), (2, 10, True, 0.5)])
    assert hour_limits(reviews).to_dict() == {10: 2}


def test_indices_are_gapless_and_games_follow_the_given_order():
    reviews = make_reviews([(70, 500, True, 5), (30, 900, True, 5), (70, 900, True, 5)])
    table = add_indices(reviews, games=[900, 500])
    assert sorted(table["player"].unique()) == [0, 1]
    assert table.loc[table["app_id"] == 900, "game"].eq(0).all()
    assert table.loc[table["app_id"] == 500, "game"].eq(1).all()


def test_turns_follow_the_dates():
    reviews = make_reviews([(1, 10, True, 5, "2022-03-01"), (1, 11, True, 5, "2020-01-01"), (1, 12, True, 5, "2021-01-01"), (2, 10, True, 5)])
    turns = add_turns(reviews, seed=0).set_index(["user_id", "app_id"])["turn"]
    assert turns.to_dict() == {(1, 11): 0, (1, 12): 1, (1, 10): 2, (2, 10): 0}


def test_reviews_from_the_same_day_are_put_in_random_order():
    # Otherwise the order of the table (for example by popularity) would decide what gets hidden.
    reviews = make_reviews([(p, g, True, 5) for p in range(500) for g in (10, 11)])
    turns = add_turns(reviews, seed=0)
    assert 0.4 < turns.loc[turns["app_id"] == 10, "turn"].mean() < 0.6


def played(n_reviews):
    """One table with a player per entry, each with that many reviews in order."""
    return pd.DataFrame([(p, t) for p, n in enumerate(n_reviews) for t in range(n)], columns=["player", "turn"])


def test_hiding_the_latest_never_hides_something_older_than_what_is_shown():
    table = played([10, 15, 37])
    hidden = hide_reviews(table, share=0.2, how="latest")
    assert hidden.groupby(table["player"]).sum().tolist() == [2, 3, 7]
    assert (table[hidden].groupby("player")["turn"].min() > table[~hidden].groupby("player")["turn"].max()).all()


def test_hiding_the_latest_works_when_some_reviews_are_already_gone():
    table = played([20] * 50)
    rest = table[~hide_reviews(table, share=0.5, how="random")]
    hidden = hide_reviews(rest, share=0.2, how="latest")
    assert hidden.groupby(rest["player"]).sum().eq(2).all()
    assert (rest[hidden].groupby("player")["turn"].min() > rest[~hidden].groupby("player")["turn"].max()).all()


def test_hiding_at_random_hides_just_as_many_but_mixes_old_and_new():
    table = played([10] * 300)
    hidden = hide_reviews(table, share=0.2, how="random", seed=0)
    assert hidden.groupby(table["player"]).sum().eq(2).all()
    assert 3.5 < table.loc[hidden, "turn"].mean() < 5.5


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


def test_test_players_never_influence_which_games_are_chosen():
    reviews = synthetic_reviews()
    before = preprocess(reviews, excluded=set(), n_games=6, min_reviews=3)
    test_players = split_players(reviews["user_id"].unique(), seed=0).loc[lambda s: s == "test"].index
    # Test players stop reviewing the top game. If they counted, it would drop out of the top 6.
    changed = reviews[~(reviews["user_id"].isin(test_players) & (reviews["app_id"] == before.games["app_id"][0]))]
    after = preprocess(changed, excluded=set(), n_games=6, min_reviews=3)
    assert list(after.games["app_id"]) == list(before.games["app_id"])


def test_result_tables_fit_together():
    out = preprocess(synthetic_reviews(), excluded={3}, n_games=8, min_reviews=5)
    assert len(out.games) == 8 and 3 not in set(out.games["app_id"])
    assert out.reviews["game"].between(0, 7).all()
    assert out.reviews["player"].nunique() == len(out.players)
    assert not out.reviews.duplicated(["player", "game"]).any()
    assert (out.reviews.groupby("player")["turn"].max() + 1 == out.reviews["player"].value_counts().sort_index()).all()
    limit = out.games["hour_limit"].to_numpy()[out.reviews["game"]]
    assert (out.reviews["a_lot"] == (out.reviews["hours"] >= limit)).all()


def test_players_with_too_few_reviews_are_dropped():
    reviews = synthetic_reviews()
    reviews = reviews[(reviews["user_id"] >= 50) | (reviews["app_id"] < 4)]   # players 0 to 49 keep only 4 reviews
    out = preprocess(reviews, excluded=set(), n_games=12, min_reviews=6)
    assert set(out.players["user_id"]) == set(range(50, 200))


def test_every_output_row_matches_the_review_it_came_from():
    reviews = synthetic_reviews()
    out = preprocess(reviews, excluded=set(), n_games=12, min_reviews=5)
    found = out.reviews.assign(user_id=out.players["user_id"].to_numpy()[out.reviews["player"]], app_id=out.games["app_id"].to_numpy()[out.reviews["game"]])
    both = reviews.merge(found, on=["user_id", "app_id"], suffixes=("_raw", ""))
    assert len(both) == len(reviews)
    assert (both["liked"] == both["is_recommended"]).all()
    assert (both["hours"] == both["hours_raw"]).all()
    assert (both["date"] == both["date_raw"]).all()


def test_reaching_the_hour_limit_exactly_counts_as_a_lot():
    reviews = make_reviews([(p, 10, True, 2 if p % 5 == 0 else 1) for p in range(20)])
    out = preprocess(reviews, excluded=set(), n_games=1, min_reviews=1)
    assert out.games["hour_limit"].item() == 2
    assert (out.reviews["a_lot"] == (out.reviews["hours"] == 2)).all()


def test_joined_tables_with_repeated_row_labels_are_fine():
    reviews = synthetic_reviews()
    joined = pd.concat([reviews[:1200], reviews[1200:].reset_index(drop=True)])
    out, expected = (preprocess(r, excluded=set(), n_games=12, min_reviews=5) for r in (joined, reviews))
    pd.testing.assert_frame_equal(out.reviews, expected.reviews)


def test_main_reads_the_files_and_removes_both_kinds_of_non_games(tmp_path):
    for folder in ("data/raw", "data/raw_tags", "manual"):
        (tmp_path / folder).mkdir(parents=True)
    raw, apps = tmp_path / "data" / "raw", range(1, 13)
    reviews = make_reviews([(p, a, a % 2 == 0, 5.0) for p in range(20) for a in apps])
    reviews.to_csv(raw / "recommendations.csv", index=False)
    pd.DataFrame({"app_id": apps, "title": [f"Game {a}" for a in apps], "date_release": "2020-01-01"}).to_csv(raw / "games.csv", index=False)
    pd.DataFrame({"app_id": apps, "tags": [[] if a == 3 else ["Action"] for a in apps]}).to_json(raw / "games_metadata.json", orient="records", lines=True)
    pd.DataFrame({"AppID": apps, "Genres": ["Utilities" if a == 1 else "Action" for a in apps], "Tags": "Puzzle"}).to_csv(tmp_path / "data/raw_tags/games.csv", index=False)
    pd.DataFrame({"app_id": [2], "title": ["Game 2"], "reason": ["film"]}).to_csv(tmp_path / "manual/not_games.csv", index=False)
    pd.DataFrame({"app_id": [3], "title": ["Game 3"], "tags": ["RPG"]}).to_csv(tmp_path / "manual/game_tags.csv", index=False)

    main(tmp_path)

    games = pd.read_parquet(tmp_path / "data/processed/games.parquet").set_index("app_id")
    assert set(games.index) == set(range(3, 13))
    assert list(games.loc[3, "tags"]) == ["Puzzle"] and games.loc[3, "tag_source"] == "second source"
    assert games.loc[4, "title"] == "Game 4"
