"""A variational autoencoder (VAE): like the plain autoencoder, but each player becomes a cloud, not a point.

The encoder gives the cloud's centre (mu) and width (sigma). In training we decode a random point of the cloud;
for predictions we decode the centre. The KL term keeps clouds close to a standard bell curve.

Play is scored only on the reviews it is shown, added up. Few reviews are weak evidence, so the
decoder cannot explain them much better from one point than from another, and the cloud stays wide.
Scoring play on all of a player's reviews would make it as confident after 2 reviews as after 20.

Thumbs are scored on all of the player's reviews, hidden ones included. Scored only on shown reviews,
the model learned to copy the thumbs it was given, which says nothing about new games.

"Played a lot" has two answers per game: if the player likes it, and if they dislike it. The chance of hate-play is
then exactly (chance of a dislike) x (chance of playing a lot, if disliked), without assuming the two are unrelated.
"""
import numpy as np
import torch
from torch import nn

from playornot.autoencoder import GAME_PRIOR, AutoencoderModel

KL_WARMUP_EPOCHS = 3      # the KL term is phased in over this many passes through the data
OPINION_UNKNOWN = 0.1     # share of shown reviews whose thumb is hidden, so "played, opinion unknown" is learned


def kl_divergence(mu, logvar):
    """How far each player's cloud is from the standard bell curve, summed over the cloud's dimensions."""
    return 0.5 * (mu ** 2 + logvar.exp() - 1 - logvar).sum(1)


def kl_scale(progress):
    """0 at the start of training, rising evenly to 1 after KL_WARMUP_EPOCHS passes."""
    return min(1.0, progress / KL_WARMUP_EPOCHS)


def vae_input(rows, cols, disliked, unknown, n_rows, n_games):
    """Liked half, disliked half, an "opinion unknown" part, and log(1 + number shown).

    Returns the input, and per player: reviews shown, thumbs known, and thumbs down among the known ones.
    """
    known = ~unknown
    place = torch.where(known, cols + n_games * (disliked > 0.5), cols + 2 * n_games)
    shown = torch.bincount(rows, minlength=n_rows).float()
    x = torch.zeros(n_rows, 3 * n_games + 1, device=cols.device)
    x[rows, place] = 1 / torch.sqrt(shown[rows])
    x[:, -1] = torch.log1p(shown)
    n_known = torch.bincount(rows[known], minlength=n_rows).float()
    return x, shown, n_known, torch.bincount(rows[known], weights=disliked[known], minlength=n_rows)


def vae_losses(play, dislike, a_lot_if_liked, a_lot_if_disliked, rows, cols, disliked, a_lot, kept):
    """Each part of the rebuild error, summed over each player's reviews and averaged over players.

    play:   only the shown (kept) reviews, so that the cloud's width reflects how much was shown
    thumbs: all reviews, so that the model must predict thumbs instead of copying the shown ones
    a_lot:  all reviews, each scored on the answer that applies (if liked, or if disliked)
    """
    n_rows = play.shape[0]
    bce = nn.functional.binary_cross_entropy_with_logits
    a_lot_logits = torch.where(disliked > 0.5, a_lot_if_disliked[rows, cols], a_lot_if_liked[rows, cols])
    return {
        "play": -torch.log_softmax(play, dim=1)[rows[kept], cols[kept]].sum() / n_rows,
        "thumbs": bce(dislike[rows, cols], disliked, reduction="sum") / n_rows,
        "a_lot": bce(a_lot_logits, a_lot, reduction="sum") / n_rows,
    }


class VAENetwork(nn.Module):
    def __init__(self, n_games, hidden, latent, dropout=0.0):
        super().__init__()
        self.n_games, self.latent = n_games, latent
        self.encoder = nn.Sequential(nn.Linear(3 * n_games + 1, hidden), nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden, 2 * latent))
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden, 4 * n_games))

    def encode(self, x):
        out = self.encoder(x)
        return out[:, :self.latent], out[:, self.latent:]   # centre, log of the squared width

    def decode(self, z):
        """Four numbers per game: play, thumbs-down correction, and the "a lot" corrections if liked and if disliked."""
        return self.decoder(z).split(self.n_games, dim=1)


class VAEModel(AutoencoderModel):
    def __init__(self, hidden, latent, hide, lr, like_weight, epochs, beta=1.0, **settings):
        super().__init__(hidden, latent, hide, lr, like_weight, epochs, **settings)
        if np.isfinite(self.half_life):
            raise ValueError("the VAE does not weight reviews by recency: leave half_life at infinity")
        self.beta = beta

    def fit(self, thumbs, check=None, ages=None, a_lot=None):
        """As the autoencoder, plus `a_lot`: same entries as thumbs, 1 if that game was played a lot."""
        if a_lot is not None and not (np.array_equal(a_lot.indptr, thumbs.indptr) and np.array_equal(a_lot.indices, thumbs.indices)):
            raise ValueError("a_lot and thumbs must list the same reviews in the same order")
        self._a_lot = None if a_lot is None else torch.as_tensor(a_lot.data, dtype=torch.float32, device=self.device)
        super().fit(thumbs, check, ages)
        del self._a_lot
        return self

    def _learn_averages(self, thumbs):
        """Also: how often each game is played a lot, separately among players who liked and who disliked it."""
        super()._learn_averages(thumbs)
        self.a_lot_logit = []
        for wanted in (0, 1):
            if self._a_lot is None:
                rate = np.full(thumbs.shape[1], 0.5)
            else:
                mine = (thumbs.data > 0.5) == wanted
                a_lot, games = self._a_lot.cpu().numpy()[mine], thumbs.indices[mine]
                count = np.bincount(games, minlength=thumbs.shape[1])
                rate = (np.bincount(games, a_lot, thumbs.shape[1]) + GAME_PRIOR * a_lot.mean()) / (count + GAME_PRIOR)
                rate = np.clip(rate, 1e-6, 1 - 1e-6)
            self.a_lot_logit.append(torch.as_tensor(np.log(rate / (1 - rate)), dtype=torch.float32, device=self.device))

    def _network(self, n_games):
        return VAENetwork(n_games, self.hidden, self.latent, self.dropout)

    def _decode(self, z, shown, n_known, known_disliked):
        play, correction, if_liked, if_disliked = self.net.decode(z)
        return play, correction + self._averages(n_known, known_disliked), if_liked + self.a_lot_logit[0], if_disliked + self.a_lot_logit[1]

    def _training_loss(self, players, generator, progress):
        rows, entry = self.reviews.entries(players)
        cols, disliked = self.reviews.indices[entry], self.reviews.data[entry]
        draw = torch.rand(2, len(rows), generator=generator, device=self.device)
        kept, unknown = draw[0] >= self.hide, draw[1] < OPINION_UNKNOWN
        x, *counts = vae_input(rows[kept], cols[kept], disliked[kept], unknown[kept], len(players), self.net.n_games)
        mu, logvar = self.net.encode(x)
        z = mu + torch.randn(mu.shape, generator=generator, device=self.device) * torch.exp(0.5 * logvar)
        outputs = self._decode(z, *counts)
        a_lot_targets = torch.zeros_like(disliked) if self._a_lot is None else self._a_lot[entry]
        parts = vae_losses(*outputs, rows, cols, disliked, a_lot_targets, kept)
        loss = parts["play"] + self.like_weight * parts["thumbs"] + self.beta * kl_scale(progress) * kl_divergence(mu, logvar).mean()
        return loss if self._a_lot is None else loss + parts["a_lot"]

    def _predict(self, part, weights=None):
        """Decode the centre of each player's cloud: play scores, then log-odds of a thumbs down, and of "a lot" if liked and if disliked."""
        x, mu, _ = self._encode_batch(part)
        return self._decode(mu, *x[1:])

    def _encode_batch(self, part):
        rows = torch.as_tensor(np.repeat(np.arange(part.shape[0]), np.diff(part.indptr)), device=self.device)
        cols = torch.as_tensor(part.indices, dtype=torch.long, device=self.device)
        disliked = torch.as_tensor(part.data, dtype=torch.float32, device=self.device)
        built = vae_input(rows, cols, disliked, torch.zeros(len(rows), dtype=torch.bool, device=self.device), part.shape[0], self.net.n_games)
        mu, logvar = self.net.encode(built[0])
        return built, mu, logvar

    @torch.no_grad()
    def encode(self, thumbs):
        """Each player's cloud: centre and width (sigma), one row per player."""
        self.net.eval()
        centres, widths = [], []
        for start in range(0, thumbs.shape[0], self.batch):
            _, mu, logvar = self._encode_batch(thumbs[start:start + self.batch])
            centres.append(mu.cpu().numpy())
            widths.append(torch.exp(0.5 * logvar).cpu().numpy())
        return np.vstack(centres), np.vstack(widths)

    def score_hate_pairs(self, thumbs, player, game, ages=None):
        """Chance that each (player, game) pair is hate-play: disliked and still played a lot."""
        return self.score_pairs(thumbs, player, game, ages) * self._chance(3, thumbs, player, game, ages)

    def score_a_lot_pairs(self, thumbs, player, game, ages=None):
        """Chance that each (player, game) pair is played a lot, liked or not."""
        liked = 1 - self.score_pairs(thumbs, player, game, ages)
        return self.score_hate_pairs(thumbs, player, game, ages) + liked * self._chance(2, thumbs, player, game, ages)
