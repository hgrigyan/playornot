"""Two features about time, built only from what would be known at the moment of prediction.

Recency: a player's older reviews count less, because taste drifts.
Trend:   games that many training players reviewed just before a player's cut-off get a boost to their
         play score, because people tend to try what is new and popular. It never touches thumbs.
"""
import numpy as np
import pandas as pd

FIRST_DAY = pd.Timestamp("2010-01-01")


def day_number(dates):
    return ((pd.to_datetime(dates) - FIRST_DAY) // pd.Timedelta(days=1)).to_numpy().astype(np.int64)


def recency_weights(age_days, half_life):
    """1 for a review on the cut-off day, then halving every `half_life` days. An endless half-life gives 1."""
    return np.power(0.5, np.asarray(age_days, dtype=np.float64) / half_life).astype(np.float32)


class Trend:
    """How often each game was reviewed in the days before a given day."""

    def __init__(self, days, games, n_games):
        self.first = int(days.min()) if len(days) else 0
        index = days - self.first
        counts = np.zeros((int(index.max()) + 2 if len(days) else 1, n_games), np.int32)
        np.add.at(counts, (index + 1, games), 1)
        self.before = np.cumsum(counts, axis=0)   # row d+1 counts reviews strictly before day first + d + 1

    def day(self, date):
        return int(day_number(pd.Series([date]))[0])

    def counts(self, cutoff_days, window):
        """Reviews per game in the `window` days before each cut-off day. The cut-off day itself never counts."""
        last = len(self.before) - 1
        end = np.clip(np.asarray(cutoff_days) - self.first, 0, last)
        start = np.clip(np.asarray(cutoff_days) - window - self.first, 0, last)
        return (self.before[end] - self.before[start]).astype(np.float32)

    def boost(self, scores, cutoff_days, window, strength):
        return scores + strength * np.log1p(self.counts(cutoff_days, window)) if strength else scores


def trend_from(reviews, players, n_games):
    """The trend of training players only, so nothing from validation or test players can leak in."""
    part = reviews[reviews["player"].isin(players.index[players["split"] == "train"])]
    return Trend(day_number(part["date"]), part["game"].to_numpy(), n_games)
