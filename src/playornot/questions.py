"""The question game: ask a stranger about a few games, and see how well we then guess what they play next.

We only ask about games the player really reviewed, so every question has a true answer (liked or disliked).
All players are asked at the same time. An "entry" is one review: one player and one of their games.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


class Pool:
    """The games each player can be asked about, with their true answers."""

    def __init__(self, thumbs):
        self.shape, self.indptr = thumbs.shape, thumbs.indptr
        self.rows = np.repeat(np.arange(thumbs.shape[0]), np.diff(thumbs.indptr))
        self.cols, self.disliked = thumbs.indices, thumbs.data


def play(strategy, pool, steps):
    """Ask every player `steps` questions. Returns the entry asked at each step, one row per player."""
    order = np.empty((pool.shape[0], steps), np.int64)
    asked = np.zeros(len(pool.cols), bool)
    for step in range(steps):
        score = np.where(asked, -np.inf, strategy.score(pool, asked, order[:, :step]))
        best = np.maximum.reduceat(score, pool.indptr[:-1])
        winners = np.flatnonzero(score == best[pool.rows])
        _, first = np.unique(pool.rows[winners], return_index=True)
        order[:, step] = winners[first]
        asked[order[:, step]] = True
    return order


def answers_after(pool, order, questions):
    """What the model has heard after the first few questions: a matrix of thumbs (1 = disliked, 0 = liked)."""
    entries = np.sort(order[:, :questions], axis=1).ravel()
    indptr = np.arange(pool.shape[0] + 1) * questions
    return sp.csr_matrix((pool.disliked[entries], pool.cols[entries], indptr), shape=pool.shape)


class Random:
    def __init__(self, seed):
        self.seed = seed

    def score(self, pool, asked, order):
        return np.random.default_rng(self.seed).random(len(pool.cols))


class Popular:
    """The most reviewed game not asked yet."""

    def __init__(self, counts):
        self.value = counts.astype(float)

    def score(self, pool, asked, order):
        return self.value[pool.cols]


class Divisive(Popular):
    """Well known and splits opinions: log(reviews) x how evenly its thumbs are divided."""

    def __init__(self, counts, dislike_rate):
        rate = np.clip(dislike_rate, 1e-6, 1 - 1e-6)
        self.value = np.log1p(counts) * -(rate * np.log2(rate) + (1 - rate) * np.log2(1 - rate))


def similarity_of_games(visible):
    """How many players two games share, from 0 (none) to 1 (all). A game is not its own neighbour."""
    shared = (visible.T @ visible).toarray().astype(np.float32)
    size = np.sqrt(np.diag(shared))
    S = np.divide(shared, np.outer(size, size), out=np.zeros_like(shared), where=shared > 0)
    np.fill_diagonal(S, 0)
    return S


class NearestThenJump:
    """Hayk's rule. Start with the most popular game. After a like, ask about the closest game.

    After a dislike, jump to the game with the highest  stay * fit - (1 - stay) * closeness to a disliked game.
    fit = how close it is to the liked games, or how popular it is while nothing has been liked.
    Both are ranks from 0 to 1 among the player's remaining games, so that they can be weighed against each other.
    stay near 1 stays close to what they liked, stay near 0 jumps far from what they disliked.
    Two values mean it moves evenly from the first to the second over ten questions.
    """

    def __init__(self, similarity, counts, stay):
        self.similarity, self.counts = similarity, counts.astype(float)
        self.start, self.end = stay if isinstance(stay, tuple) else (stay, stay)

    def score(self, pool, asked, order):
        popular = self.counts[pool.cols]
        if order.shape[1] == 0:
            return popular
        step, liked_closeness, disliked_closeness = order.shape[1], np.zeros(len(pool.cols)), np.zeros(len(pool.cols))
        likes = np.zeros(pool.shape[0])
        for i in range(step):
            close = self.similarity[pool.cols[order[:, i]][pool.rows], pool.cols]
            disliked = pool.disliked[order[:, i]] > 0.5
            likes += ~disliked
            liked_closeness += np.where(disliked[pool.rows], 0, close)
            disliked_closeness = np.maximum(disliked_closeness, np.where(disliked[pool.rows], close, 0))
        rank = lambda value: pd.Series(np.where(asked, np.nan, value)).groupby(pool.rows).rank(pct=True).to_numpy()
        fit = np.where(likes[pool.rows] > 0, rank(liked_closeness), rank(popular))
        stay = self.start + (self.end - self.start) * min(1.0, (step - 1) / 8)
        jump = stay * fit - (1 - stay) * rank(disliked_closeness)
        last_liked = (pool.disliked[order[:, -1]] < 0.5)[pool.rows]
        return np.nan_to_num(np.where(last_liked, close, jump), nan=-np.inf)


@torch.no_grad()
def cloud_size_after(model, pool, asked, chunk=200_000):
    """For every entry: how big the player's cloud would be if that game were answered "liked", and if "disliked".

    Size is the sum of log(width) over all dimensions. The input is a sum over reviews, so the first layer of the
    encoder can be added up instead of building a 15,001-number input for every imagined answer.
    """
    model.net.eval()
    first, last = model.net.encoder[0], model.net.encoder[-1]
    n_games, device = pool.shape[1], first.weight.device
    weight = first.weight.T   # one row per input slot
    rows, cols = (torch.as_tensor(a, dtype=torch.long, device=device) for a in (pool.rows, pool.cols))
    disliked, known = torch.as_tensor(pool.disliked > 0.5, device=device), torch.as_tensor(asked, device=device)
    heard = torch.zeros(pool.shape[0], weight.shape[1], device=device)
    heard.index_add_(0, rows[known], weight[cols[known] + n_games * disliked[known]])
    count = torch.bincount(rows[known], minlength=pool.shape[0]).float() + 1   # reviews known after the new answer
    sizes = []
    for answer in (0, 1):
        parts = []
        for start in range(0, len(rows), chunk):
            r, c = rows[start:start + chunk], cols[start:start + chunk]
            hidden = (heard[r] + weight[c + n_games * answer]) / torch.sqrt(count[r])[:, None]
            hidden = torch.tanh(hidden + weight[-1] * torch.log1p(count[r])[:, None] + first.bias)
            parts.append(0.5 * last(hidden)[:, model.latent:].sum(1))
        sizes.append(torch.cat(parts).cpu().numpy())
    return sizes


class Shrink:
    """The VAE's choice: the question expected to shrink the player's cloud the most.

    Imagine both answers, weigh them by how likely the VAE thinks each one is, and pick the smallest expected cloud.
    """

    def __init__(self, model):
        self.model = model

    def score(self, pool, asked, order):
        liked, disliked = cloud_size_after(self.model, pool, asked)
        chance = self.model.score_pairs(answers_after(pool, order, order.shape[1]), pool.rows, pool.cols)
        return -(chance * disliked + (1 - chance) * liked)


def paired_gap(a, b, draws=2000, seed=0):
    """Average gap between two methods on the same players, with the 95% range from redrawing the players."""
    difference = a - b
    rng, n = np.random.default_rng(seed), len(difference)
    means = np.array([difference[rng.integers(n, size=n)].mean() for _ in range(draws)])
    low, high = np.percentile(means, [2.5, 97.5])
    return {"gap": float(difference.mean()), "low": float(low), "high": float(high)}
