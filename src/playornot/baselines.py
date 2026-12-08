"""Simple models that the VAE has to beat.

Every play model has fit(X) and score(X_visible), where X is a players x games matrix of 0 and 1,
and score returns one number per game (higher = more likely to be played next).
"""
import numpy as np
import scipy.sparse as sp


class Popularity:
    """Recommends the most reviewed games to everyone. Only a sanity check."""

    def fit(self, X, gram=None):
        self.counts = np.asarray(X.sum(0), dtype=np.float32).ravel()
        return self

    def score(self, X):
        return np.tile(self.counts, (X.shape[0], 1))


class EASE:
    """A linear autoencoder without a middle layer (Steck, 2019).

    It learns how much reviewing game j says about game i, with the rule that a game cannot predict
    itself. Training is one formula: B = I - P / diag(P), with P the inverse of X^T X + reg * I.
    """

    def __init__(self, reg):
        self.reg = reg

    def fit(self, X, gram=None):
        G = (X.T @ X).toarray().astype(np.float64) if gram is None else gram.astype(np.float64)
        G[np.diag_indices_from(G)] += self.reg
        P = np.linalg.inv(G)
        B = -P / np.diag(P)
        B[np.diag_indices_from(B)] = 0
        self.weights = B.astype(np.float32)
        return self

    def score(self, X):
        return X @ self.weights


class ItemKNN:
    """Recommends games that share players with the ones you reviewed.

    similarity(i, j) = shared players / (sqrt(players of i * players of j) + shrink).
    Shrink lowers similarities that rest on few players. Each game keeps only its closest neighbours.
    """

    def __init__(self, neighbours, shrink):
        self.neighbours, self.shrink = int(neighbours), shrink

    def fit(self, X, gram=None):
        C = (X.T @ X).toarray().astype(np.float64) if gram is None else gram.astype(np.float64)
        size = np.sqrt(np.diag(C))
        S = np.divide(C, np.outer(size, size) + self.shrink, out=np.zeros_like(C), where=C > 0)
        np.fill_diagonal(S, 0)
        k = min(self.neighbours, S.shape[0] - 1)
        drop = np.argpartition(-S, k, axis=0)[k:]
        np.put_along_axis(S, drop, 0, axis=0)
        self.similarity = sp.csr_matrix(S.astype(np.float32))
        return self

    def score(self, X):
        return (X @ self.similarity).toarray()


def solve_rows(indptr, indices, weights, targets, Y, base, steps, x0=None, block_nnz=1_000_000):
    """Solve one small linear system per row of a sparse matrix, all at once.

    For row u with entries e:  (base + sum_e weights_e * y_e y_e^T) x_u = sum_e targets_e * y_e
    This is the regression at the heart of matrix factorization. We use conjugate gradient, which
    needs only multiplications, so millions of players can be solved without building their matrices.
    """
    n, k = len(indptr) - 1, Y.shape[1]
    X = np.zeros((n, k), Y.dtype) if x0 is None else x0.astype(Y.dtype, copy=True)
    start = 0
    while start < n and k:
        end = max(start + 1, np.searchsorted(indptr, indptr[start] + block_nnz, side="right") - 1)
        lo, hi = indptr[start], indptr[end]
        local = (indptr[start:end + 1] - lo).astype(np.int64)
        rows = np.repeat(np.arange(end - start), np.diff(local))
        Ye, w = Y[indices[lo:hi]], weights[lo:hi]

        def per_row(values):   # sums values_e * y_e for each row
            return sp.csr_matrix((values, np.arange(hi - lo), local), shape=(end - start, hi - lo)) @ Ye

        def multiply(x):
            return x @ base + per_row(w * np.einsum("ek,ek->e", x[rows], Ye))

        x = X[start:end]   # a view: updating x fills in X
        r = per_row(targets[lo:hi]) - multiply(x)
        p, rr = r.copy(), np.einsum("uk,uk->u", r, r)
        for _ in range(steps):
            Ap = multiply(p)
            step = rr / np.maximum(np.einsum("uk,uk->u", p, Ap), 1e-20)
            x += step[:, None] * p
            r -= step[:, None] * Ap
            rr_new = np.einsum("uk,uk->u", r, r)
            p = r + (rr_new / np.maximum(rr, 1e-20))[:, None] * p
            rr = rr_new
        start = end
    return X


def _transpose(X):
    """Transpose a sparse matrix without losing entries whose value is 0."""
    rows = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr))
    order = np.argsort(X.indices, kind="stable")
    indptr = np.concatenate([[0], np.cumsum(np.bincount(X.indices, minlength=X.shape[1]))])
    return sp.csr_matrix((X.data[order], rows[order], indptr), shape=X.shape[::-1])


class ImplicitALS:
    """Matrix factorization for "will you play it?" (Hu, Koren and Volinsky, 2008).

    Every player and game gets `factors` numbers, and score = player numbers . game numbers.
    Reviewed games count as a strong "yes" (weight 1 + alpha), all other games as a weak "no".
    Training alternates: solve all players with the games fixed, then all games with the players fixed.
    """

    def __init__(self, factors, reg=0.1, alpha=10.0, iterations=10, cg_steps=3, fold_steps=12, seed=0):
        self.factors, self.reg, self.alpha, self.iterations = int(factors), reg, alpha, int(iterations)
        self.cg_steps, self.fold_steps, self.seed = cg_steps, fold_steps, seed

    def _solve(self, X, other, x0, steps, base=None):
        ones = np.ones(X.nnz, np.float32)
        if base is None:
            base = other.T @ other + self.reg * np.eye(self.factors, dtype=np.float32)
        return solve_rows(X.indptr, X.indices, self.alpha * ones, (1 + self.alpha) * ones, other, base, steps, x0)

    def fit_gram(self):
        """The shared part of every new player's system. The games no longer change, so compute it once."""
        self.gram = self.games.T @ self.games + self.reg * np.eye(self.factors, dtype=np.float32)

    def fit(self, X, gram=None):
        rng = np.random.default_rng(self.seed)
        players = rng.normal(0, 0.01, (X.shape[0], self.factors)).astype(np.float32)
        self.games = rng.normal(0, 0.01, (X.shape[1], self.factors)).astype(np.float32)
        Xt = _transpose(X)
        for _ in range(self.iterations):
            players = self._solve(X, self.games, players, self.cg_steps)
            self.games = self._solve(Xt, players, self.games, self.cg_steps)
        self.fit_gram()
        return self

    def score(self, X):
        """New players get their numbers by solving their row with the games fixed."""
        return self._solve(X, self.games, None, self.fold_steps, self.gram) @ self.games.T


class ThumbsMF:
    """Matrix factorization for "will you give it a thumbs down?".

    prediction = average + player effect + game effect + player numbers . game numbers
    With factors=0 this is exactly the "game + player averages" baseline.
    """

    def __init__(self, factors, reg=10.0, iterations=10, cg_steps=4, fold_steps=12, seed=0):
        self.factors, self.reg, self.iterations = int(factors), reg, int(iterations)
        self.cg_steps, self.fold_steps, self.seed = cg_steps, fold_steps, seed

    def _solve(self, R, other, other_bias, x0, steps):
        """Solve one side. The extra column of 1s turns the last solved number into the effect."""
        features = np.hstack([other, np.ones((len(other), 1), np.float32)])
        targets = (R.data - self.average - other_bias[R.indices]).astype(np.float32)
        base = self.reg * np.eye(self.factors + 1, dtype=np.float32)
        found = solve_rows(R.indptr, R.indices, np.ones(R.nnz, np.float32), targets, features, base, steps, x0)
        return found[:, :-1], found[:, -1]

    def fit(self, R, gram=None):
        rng = np.random.default_rng(self.seed)
        self.average = float(R.data.mean())
        players = rng.normal(0, 0.01, (R.shape[0], self.factors)).astype(np.float32)
        self.games = rng.normal(0, 0.01, (R.shape[1], self.factors)).astype(np.float32)
        player_bias, self.game_bias = np.zeros(R.shape[0], np.float32), np.zeros(R.shape[1], np.float32)
        Rt = _transpose(R)
        for _ in range(self.iterations):
            players, player_bias = self._solve(R, self.games, self.game_bias, np.column_stack([players, player_bias]), self.cg_steps)
            self.games, self.game_bias = self._solve(Rt, players, player_bias, np.column_stack([self.games, self.game_bias]), self.cg_steps)
        return self

    def score_pairs(self, R, player, game):
        """Thumbs-down scores for (player, game) pairs. R holds the visible thumbs of these players."""
        numbers, effect = self._solve(R, self.games, self.game_bias, None, self.fold_steps)
        return self.average + effect[player] + self.game_bias[game] + np.einsum("pk,pk->p", numbers[player], self.games[game])
