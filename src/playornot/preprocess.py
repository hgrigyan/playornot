"""Turn the raw Steam reviews into small, clean tables for training.

Run from the project folder:  python -m playornot.preprocess   (with src on PYTHONPATH)
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from playornot.tags import merge_tags, official_software, read_manual_tags, read_second_source

N_GAMES = 5000
MIN_REVIEWS = 10
MIN_TYPICAL_HOURS = 0.1   # below this, "played a lot" has no meaning
REFUND_HOURS = 2.0        # Steam refunds games played for less than this


@dataclass
class Processed:
    reviews: pd.DataFrame   # one row per player and game
    players: pd.DataFrame   # row number = player number
    games: pd.DataFrame     # row number = game number


def drop_repeat_reviews(reviews):
    """If a player reviewed a game twice, keep the latest review."""
    return reviews.sort_values("date", kind="stable").drop_duplicates(["user_id", "app_id"], keep="last")


def select_games(reviews, n_games, excluded):
    """The most reviewed games, without excluded ones and games nobody really plays."""
    stats = reviews.groupby("app_id")["hours"].agg(["size", "median"])
    stats = stats[(stats["median"] >= MIN_TYPICAL_HOURS) & ~stats.index.isin(list(excluded))]
    return stats.sort_values("size", ascending=False, kind="stable").index[:n_games]


def keep_active_players(reviews, min_reviews):
    counts = reviews["user_id"].value_counts()
    return reviews[reviews["user_id"].isin(counts.index[counts >= min_reviews])]


def split_players(players, seed):
    """Put each player in train (80%), val (10%) or test (10%)."""
    order = np.random.default_rng(seed).permutation(np.sort(np.asarray(players)))
    n_small = len(order) // 10
    split = np.full(len(order), "train", dtype=object)
    split[:n_small] = "test"
    split[n_small:2 * n_small] = "val"
    return pd.Series(split, index=order, name="split")


def hour_limits(reviews):
    """Hours needed to count as "played a lot".

    Twice the typical playtime *and* in the top 25% for that game, and never below the refund limit.
    Twice the median alone is too easy for online games (39% of VRChat players reach it), and the
    top 25% alone is too easy for story games (7 hours of a 5 hour game).
    """
    hours = reviews.groupby("app_id")["hours"]
    return np.maximum(2 * hours.median(), hours.quantile(0.75)).clip(lower=REFUND_HOURS).rename("hour_limit")


def add_indices(reviews, games):
    """Number the players and games from 0, so they can be rows and columns of a table."""
    game_number = pd.Series(np.arange(len(games)), index=games)
    return reviews.assign(
        player=np.unique(reviews["user_id"], return_inverse=True)[1].astype("int32"),
        game=reviews["app_id"].map(game_number).astype("int32"),
    )


def add_turns(reviews, seed):
    """Number each player's reviews from 0 (oldest) up. Reviews from the same day get a random order."""
    shuffled = reviews.assign(tie=np.random.default_rng(seed).random(len(reviews))).sort_values(["date", "tie"])
    return reviews.assign(turn=shuffled.groupby("user_id").cumcount().astype("int32"))


def hide_reviews(reviews, share, how, seed=0):
    """Choose which of each player's reviews the model may not see. Returns True for hidden reviews.

    "latest" hides the newest ones, like real use: know the past, predict what comes next.
    "random" hides any of them. It is easier, because the model can see reviews from after a hidden one.
    """
    if how == "latest":
        position = reviews["turn"]
    elif how == "random":
        order = pd.Series(np.random.default_rng(seed).random(len(reviews)), index=reviews.index)
        position = order.groupby(reviews["player"]).rank(method="first") - 1
    else:
        raise ValueError(f"how must be 'latest' or 'random', not {how!r}")
    total = reviews.groupby("player")["turn"].transform("size")
    n_hidden = np.floor(share * total + 1e-9)   # the tiny number guards against 0.7 * 10 = 6.999...
    return position >= total - n_hidden


def preprocess(reviews, excluded, n_games=N_GAMES, min_reviews=MIN_REVIEWS, seed=0):
    reviews = drop_repeat_reviews(reviews)

    # Split first. Everything we learn from the data below uses training players only.
    split = split_players(reviews["user_id"].unique(), seed)
    training_players = split.index[split == "train"]

    games = select_games(reviews[reviews["user_id"].isin(training_players)], n_games, excluded)
    reviews = keep_active_players(reviews[reviews["app_id"].isin(games)], min_reviews)
    limits = hour_limits(reviews[reviews["user_id"].isin(training_players)]).reindex(games)
    if limits.isna().any():
        raise ValueError(f"{limits.isna().sum()} games have no reviews from training players")

    reviews = add_turns(add_indices(reviews, games), seed)
    table = pd.DataFrame({
        "player": reviews["player"],
        "game": reviews["game"],
        "turn": reviews["turn"],
        "date": reviews["date"],
        "liked": reviews["is_recommended"],
        "a_lot": reviews["hours"] >= reviews["app_id"].map(limits),
        "hours": reviews["hours"],
    }).sort_values(["player", "turn"], ignore_index=True)
    user_ids = np.unique(reviews["user_id"])
    players = pd.DataFrame({"user_id": user_ids, "split": split.loc[user_ids].to_numpy()})
    return Processed(table, players, pd.DataFrame({"app_id": games, "hour_limit": limits.to_numpy()}))


def main(root=Path(".")):
    raw, out = root / "data" / "raw", root / "data" / "processed"
    reviews = pd.read_csv(
        raw / "recommendations.csv",
        usecols=["app_id", "date", "is_recommended", "hours", "user_id"],
        dtype={"app_id": "int32", "is_recommended": "bool", "hours": "float32", "user_id": "int32"},
        parse_dates=["date"],
    )
    second_source = root / "data" / "raw_tags" / "games.csv"
    excluded = official_software(second_source) | set(pd.read_csv(root / "manual" / "not_games.csv")["app_id"])
    result = preprocess(reviews, excluded)

    info = pd.read_csv(raw / "games.csv", parse_dates=["date_release"]).set_index("app_id")[["title", "date_release"]]
    original = pd.read_json(raw / "games_metadata.json", lines=True).set_index("app_id")["tags"]
    tags = merge_tags(
        original.loc[result.games["app_id"]],
        read_second_source(second_source),
        read_manual_tags(root / "manual" / "game_tags.csv"),
    )
    games = result.games.join(info, on="app_id").join(tags, on="app_id")

    out.mkdir(parents=True, exist_ok=True)
    result.reviews.to_parquet(out / "reviews.parquet", index=False)
    result.players.to_parquet(out / "players.parquet", index=False)
    games.to_parquet(out / "games.parquet", index=False)
    print(f"{len(result.players):,} players, {len(games):,} games, {len(result.reviews):,} reviews")
    print(result.players["split"].value_counts().to_string())
    print(games["tag_source"].value_counts().to_string())


if __name__ == "__main__":
    main()
