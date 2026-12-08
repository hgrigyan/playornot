"""A variational autoencoder (VAE): like the plain autoencoder, but each player becomes a cloud, not a point.

The encoder gives the cloud's centre (mu) and width (sigma). In training we decode a random point of the cloud;
for predictions we decode the centre. The KL term keeps clouds close to a standard bell curve.

Play is scored only on the reviews it is shown, added up. Few reviews are weak evidence, so the
decoder cannot explain them much better from one point than from another, and the cloud stays wide.
Scoring play on all of a player's reviews would make it as confident after 2 reviews as after 20.

Thumbs are scored on all of the player's reviews, hidden ones included. Scored only on shown reviews,
the model learned to copy the thumbs it was given, which says nothing about new games.
"""
import numpy as np
import torch
from torch import nn

from playornot.autoencoder import AutoencoderModel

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


def vae_losses(play, dislike, a_lot_logits, rows, cols, disliked, a_lot, kept):
    """Each part of the rebuild error, summed over each player's reviews and averaged over players.

    play:   only the shown (kept) reviews, so that the cloud's width reflects how much was shown
    thumbs: all reviews, so that the model must predict thumbs instead of copying the shown ones
    a_lot:  only the shown reviews
    """
    n_rows = play.shape[0]
    bce = nn.functional.binary_cross_entropy_with_logits
    return {
        "play": -torch.log_softmax(play, dim=1)[rows[kept], cols[kept]].sum() / n_rows,
        "thumbs": bce(dislike[rows, cols], disliked, reduction="sum") / n_rows,
        "a_lot": bce(a_lot_logits[rows[kept], cols[kept]], a_lot[kept], reduction="sum") / n_rows,
    }


class VAENetwork(nn.Module):
    def __init__(self, n_games, hidden, latent, dropout=0.0):
        super().__init__()
        self.n_games, self.latent = n_games, latent
        self.encoder = nn.Sequential(nn.Linear(3 * n_games + 1, hidden), nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden, 2 * latent))
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden, 3 * n_games))

    def encode(self, x):
        out = self.encoder(x)
        return out[:, :self.latent], out[:, self.latent:]   # centre, log of the squared width

    def decode(self, z):
        out = self.decoder(z)
        n = self.n_games
        return out[:, :n], out[:, n:2 * n], out[:, 2 * n:]   # play, thumbs-down correction, played a lot


class VAEModel(AutoencoderModel):
    def __init__(self, hidden, latent, hide, lr, like_weight, epochs, beta=1.0, **settings):
        super().__init__(hidden, latent, hide, lr, like_weight, epochs, **settings)
        self.beta = beta

    def fit(self, thumbs, check=None, ages=None, a_lot=None):
        """As the autoencoder, plus `a_lot`: same entries as thumbs, 1 if that game was played a lot."""
        self._a_lot = None if a_lot is None else torch.as_tensor(a_lot.data, dtype=torch.float32, device=self.device)
        super().fit(thumbs, check, ages)
        del self._a_lot
        return self

    def _network(self, n_games):
        return VAENetwork(n_games, self.hidden, self.latent, self.dropout)

    def _decode(self, z, shown, n_known, known_disliked):
        play, correction, a_lot = self.net.decode(z)
        return play, correction + self._averages(n_known, known_disliked), a_lot

    def _training_loss(self, players, generator, progress):
        rows, entry = self.reviews.entries(players)
        cols, disliked = self.reviews.indices[entry], self.reviews.data[entry]
        draw = torch.rand(2, len(rows), generator=generator, device=self.device)
        kept, unknown = draw[0] >= self.hide, draw[1] < OPINION_UNKNOWN
        x, *counts = vae_input(rows[kept], cols[kept], disliked[kept], unknown[kept], len(players), self.net.n_games)
        mu, logvar = self.net.encode(x)
        z = mu + torch.randn(mu.shape, generator=generator, device=self.device) * torch.exp(0.5 * logvar)
        play, dislike, a_lot = self._decode(z, *counts)
        a_lot_targets = torch.zeros_like(disliked) if self._a_lot is None else self._a_lot[entry]
        parts = vae_losses(play, dislike, a_lot, rows, cols, disliked, a_lot_targets, kept)
        loss = parts["play"] + self.like_weight * parts["thumbs"] + self.beta * kl_scale(progress) * kl_divergence(mu, logvar).mean()
        return loss if self._a_lot is None else loss + parts["a_lot"]

    def _predict(self, part, weights=None):
        """Decode the centre of each player's cloud: play scores, thumbs-down and played-a-lot log-odds."""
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

    def score_a_lot_pairs(self, thumbs, player, game, ages=None):
        """Chance that each (player, game) pair is played a lot."""
        return self._chance(2, thumbs, player, game, ages)
