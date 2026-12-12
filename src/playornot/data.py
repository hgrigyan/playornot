"""Turn the processed tables into the matrices the models use."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from playornot.preprocess import hide_reviews
from playornot.time_features import day_number

HIDDEN_SHARE = 0.2


@dataclass
class Group:
    """One group of players (train, val or test). Row i of every matrix is the same player."""
    visible: sp.csr_matrix          # 1 where the model may see that the player reviewed the game
    visible_thumbs: sp.csr_matrix   # same entries, value 1 for a thumbs down and 0 for a thumbs up
    hidden: sp.csr_matrix | None    # the latest reviews, which the model must guess (None for training players)
    hidden_player: np.ndarray       # for each hidden review: its row
    hidden_games: np.ndarray        # ... its game
    hidden_disliked: np.ndarray     # ... and 1 if it was a thumbs down
    visible_a_lot: sp.csr_matrix    # same entries as visible: 1 if the player played that game a lot
    hidden_a_lot: np.ndarray        # for each hidden review: 1 if it was played a lot
    visible_age: sp.csr_matrix      # same entries as visible: days between the review and the player's cut-off
    cutoff_day: np.ndarray          # per player: the day of their last visible review (days since 2010-01-01)


def load(root=Path(".")):
    folder = root / "data" / "processed"
    return tuple(pd.read_parquet(folder / f"{name}.parquet") for name in ("reviews", "players", "games"))


def _matrix(rows, games, values, n_rows, n_games):
    """A sparse matrix that keeps entries with value 0, so that a thumbs up is not lost."""
    order = np.lexsort((games, rows))
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows, minlength=n_rows))])
    return sp.csr_matrix((values[order].astype(np.float32), games[order], indptr), shape=(n_rows, n_games))


def build_group(reviews, players, split, n_games, hidden_share=HIDDEN_SHARE, min_reviews=0):
    """The matrices for one group. Outside training, each player's latest `hidden_share` of reviews is hidden."""
    ids = players.index[players["split"] == split].to_numpy()
    part = reviews[reviews["player"].isin(ids)]
    if min_reviews:
        counts = part["player"].value_counts()
        ids = np.sort(counts.index[counts >= min_reviews].to_numpy())
        part = part[part["player"].isin(ids)]
    rows = np.searchsorted(ids, part["player"].to_numpy())
    hidden = np.zeros(len(part), bool) if split == "train" else hide_reviews(part, hidden_share, "latest").to_numpy()
    games, disliked = part["game"].to_numpy(), (~part["liked"]).to_numpy().astype(np.int8)
    a_lot = part["a_lot"].to_numpy().astype(np.int8)
    days = day_number(part["date"])
    cutoff = np.full(len(ids), np.iinfo(np.int64).min)
    np.maximum.at(cutoff, rows[~hidden], days[~hidden])

    def matrix(mask, values):
        return _matrix(rows[mask], games[mask], values[mask], len(ids), n_games)

    shown, ones = ~hidden, np.ones(len(part))
    return Group(
        visible=matrix(shown, ones),
        visible_thumbs=matrix(shown, disliked),
        hidden=None if split == "train" else matrix(hidden, ones),
        hidden_player=rows[hidden],
        hidden_games=games[hidden],
        hidden_disliked=disliked[hidden],
        visible_a_lot=matrix(shown, a_lot),
        hidden_a_lot=a_lot[hidden],
        visible_age=matrix(shown, cutoff[rows] - days),
        cutoff_day=cutoff,
    )
