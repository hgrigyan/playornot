"""Judging hate-play: a thumbs down for a game the player still played a lot.

No model may use how long the player played their older games. Those hours were counted at the end of 2022, so they
include play from after the moment we pretend to be at.
"""
import numpy as np
import pandas as pd


def _log_odds(rate):
    rate = np.clip(rate, 1e-6, 1 - 1e-6)
    return np.log(rate / (1 - rate))


def _rates(index, values, size, prior, overall):
    return (np.bincount(index, values, size) + prior * overall) / (np.bincount(index, minlength=size) + prior)


class HateAverages:
    """The simple rival: counting only.

    (how disliked is the game, how critical is the player) x (how many of this game's haters played it a lot).
    Every rate is pulled towards the overall rate, as if there were `prior` extra average reviews.
    peek=True also uses how often the player's older games were played a lot, which no honest model may know.
    """

    def __init__(self, game_prior, player_prior, a_lot_prior, peek=False):
        self.game_prior, self.player_prior, self.a_lot_prior, self.peek = game_prior, player_prior, a_lot_prior, peek

    def fit(self, thumbs, a_lot):
        size, bad = thumbs.shape[1], thumbs.data > 0.5
        self.base, self.a_lot_base = thumbs.data.mean(), a_lot.data[bad].mean()
        self.any_a_lot = a_lot.data.mean()
        self.game = _rates(thumbs.indices, thumbs.data, size, self.game_prior, self.base)
        self.a_lot = _rates(thumbs.indices[bad], a_lot.data[bad], size, self.a_lot_prior, self.a_lot_base)
        return self

    def score_pairs(self, thumbs, player, game, a_lot=None):
        rows = np.repeat(np.arange(thumbs.shape[0]), np.diff(thumbs.indptr))
        critical = _rates(rows, thumbs.data, thumbs.shape[0], self.player_prior, self.base)
        dislike = _log_odds(self.game[game]) + _log_odds(critical[player]) - _log_odds(self.base)
        stays = _log_odds(self.a_lot[game])
        if self.peek:
            habit = _rates(rows, a_lot.data, thumbs.shape[0], self.player_prior, self.any_a_lot)
            stays = stays + _log_odds(habit[player]) - _log_odds(self.any_a_lot)
        return 1 / (1 + np.exp(-dislike)) / (1 + np.exp(-stays))


def within_game_auc(game, hate, score, weight=None):
    """Of two people who played the same game, one a hate-player: how often does that one get the higher score?

    0.5 is guessing. A model that only knows which games are hate-played scores exactly 0.5, because it gives both
    people the same score. Ties count half. All such pairs, over all games, count equally.
    """
    table = pd.DataFrame({"game": game, "score": score, "hate": np.asarray(hate, float), "w": 1.0 if weight is None else np.asarray(weight, float)})
    table["good"], table["bad"] = table["w"] * (1 - table["hate"]), table["w"] * table["hate"]
    steps = table.groupby(["game", "score"], sort=True)[["good", "bad"]].sum()
    below = steps.groupby(level="game")["good"].cumsum() - steps["good"]
    totals = steps.groupby(level="game").sum()
    return float((steps["bad"] * (below + steps["good"] / 2)).sum() / (totals["good"] * totals["bad"]).sum())


def player_draws(player, draws, seed=0):
    """Redraw the players many times. Each draw says how often each review counts: as often as its player was drawn."""
    _, index = np.unique(player, return_inverse=True)
    rng, n = np.random.default_rng(seed), index.max() + 1
    for _ in range(draws):
        yield np.bincount(rng.integers(n, size=n), minlength=n)[index]
