"""A plain autoencoder: squeeze a player's reviews into a few numbers, then rebuild them.

Input  = liked games + disliked games + how many reviews were shown
Middle = `latent` numbers that summarise the player's taste
Output = for every game, a "will you play it?" score and a "will you give it a thumbs down?" score

During training some reviews are hidden at random, and the model must rebuild all of them.
That is how it learns to predict games it cannot see.
"""
import copy

import numpy as np
import torch
from torch import nn


class Reviews:
    """All players' reviews kept on the GPU, so that batches are cut there instead of on the CPU."""

    def __init__(self, thumbs, device):
        self.shape = thumbs.shape
        self.indptr = torch.as_tensor(thumbs.indptr, dtype=torch.long, device=device)
        self.indices = torch.as_tensor(thumbs.indices, dtype=torch.long, device=device)
        self.data = torch.as_tensor(thumbs.data, dtype=torch.float32, device=device)

    def batch(self, players):
        """For the given players: each review's row in the batch, its game, and 1 if it was a thumbs down."""
        starts = self.indptr[players]
        lengths = self.indptr[players + 1] - starts
        rows = torch.repeat_interleave(torch.arange(len(players), device=starts.device), lengths)
        first = torch.cumsum(lengths, 0) - lengths
        entry = starts[rows] + torch.arange(len(rows), device=starts.device) - first[rows]
        return rows, self.indices[entry], self.data[entry]


def _as_batch(thumbs, device):
    return Reviews(thumbs, device).batch(torch.arange(thumbs.shape[0], device=device))


def build_input(rows, cols, disliked, n_rows, n_games, hide=0.0, generator=None):
    """Turn reviews into the model's input.

    Each shown review becomes a 1 in the liked or the disliked half, divided by sqrt(number shown),
    so that players with many reviews do not get bigger inputs. The last column is log(1 + number shown).
    """
    cols = cols + n_games * (disliked > 0.5)
    if hide > 0:
        keep = torch.rand(len(cols), generator=generator, device=cols.device) >= hide
        rows, cols = rows[keep], cols[keep]
    shown = torch.bincount(rows, minlength=n_rows).float()
    x = torch.zeros(n_rows, 2 * n_games + 1, device=cols.device)
    x[rows, cols] = 1 / torch.sqrt(shown[rows])
    x[:, -1] = torch.log1p(shown)
    return x


def make_input(thumbs, hide, generator=None, device="cpu"):
    """build_input for a sparse matrix of thumbs (1 = thumbs down, 0 = thumbs up)."""
    return build_input(*_as_batch(thumbs, device), thumbs.shape[0], thumbs.shape[1], hide, generator)


def batch_losses(play_logits, thumb_logits, rows, cols, disliked):
    """Both losses, summed over each player's reviews and averaged over players.

    play:   how surprised the model is by the games the player really reviewed (softmax over all games)
    thumbs: how wrong its thumbs-down guesses are, only for games the player reviewed
    """
    n_rows = play_logits.shape[0]
    play = -torch.log_softmax(play_logits, dim=1)[rows, cols].sum() / n_rows
    thumbs = nn.functional.binary_cross_entropy_with_logits(thumb_logits[rows, cols], disliked, reduction="sum") / n_rows
    return play, thumbs


def loss_terms(play_logits, thumb_logits, target):
    """batch_losses for a sparse matrix of targets."""
    return batch_losses(play_logits, thumb_logits, *_as_batch(target, play_logits.device))


class Network(nn.Module):
    def __init__(self, n_games, hidden, latent):
        super().__init__()
        self.n_games = n_games
        self.encoder = nn.Sequential(nn.Linear(2 * n_games + 1, hidden), nn.Tanh(), nn.Linear(hidden, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.Tanh(), nn.Linear(hidden, 2 * n_games))

    def forward(self, x):
        out = self.decoder(self.encoder(x))
        return out[:, :self.n_games], out[:, self.n_games:]


class AutoencoderModel:
    def __init__(self, hidden, latent, hide, lr, like_weight, epochs, batch=512, patience=3, seed=0, device=None):
        self.hidden, self.latent, self.hide, self.lr = int(hidden), int(latent), hide, lr
        self.like_weight, self.epochs, self.batch, self.patience, self.seed = like_weight, int(epochs), int(batch), patience, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, thumbs, check=None):
        """Train on the players in `thumbs`. check(model) returns a score to maximise after each epoch (early stopping)."""
        torch.manual_seed(self.seed)
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        reviews, (n_players, n_games) = Reviews(thumbs, self.device), thumbs.shape
        self.net = Network(n_games, self.hidden, self.latent).to(self.device)
        on_gpu = self.device.startswith("cuda")
        torch.backends.cuda.matmul.allow_tf32 = on_gpu   # faster GPU matrix maths, with slightly less precision
        optimiser = torch.optim.Adam(self.net.parameters(), lr=self.lr, fused=on_gpu)
        best, waited, self.best_epoch, best_state = -np.inf, 0, 0, None
        for epoch in range(1, self.epochs + 1):
            self.net.train()
            order = torch.randperm(n_players, generator=generator, device=self.device)
            for start in range(0, n_players, self.batch):
                rows, cols, disliked = reviews.batch(order[start:start + self.batch])
                n_rows = min(self.batch, n_players - start)
                play, dislike = self.net(build_input(rows, cols, disliked, n_rows, n_games, self.hide, generator))
                play_loss, thumbs_loss = batch_losses(play, dislike, rows, cols, disliked)
                optimiser.zero_grad()
                (play_loss + self.like_weight * thumbs_loss).backward()
                optimiser.step()
            self.epochs_run = epoch
            if check is None:
                continue
            mark = check(self)
            if mark > best:
                best, waited, self.best_epoch, best_state = mark, 0, epoch, copy.deepcopy(self.net.state_dict())
            else:
                waited += 1
                if waited >= self.patience:
                    break
        if best_state is None:
            self.best_epoch = self.epochs_run
        else:
            self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def _outputs(self, thumbs):
        self.net.eval()
        for start in range(0, thumbs.shape[0], self.batch):
            play, dislike = self.net(make_input(thumbs[start:start + self.batch], 0.0, device=self.device))
            yield start, play, dislike

    def score(self, thumbs):
        """Play scores for every game (higher = more likely to be reviewed next)."""
        return np.vstack([play.cpu().numpy() for _, play, _ in self._outputs(thumbs)])

    def score_pairs(self, thumbs, player, game):
        """Chance of a thumbs down for each (player, game) pair. player numbers are rows of `thumbs`."""
        result = np.empty(len(player), np.float32)
        for start, _, dislike in self._outputs(thumbs):
            mask = (player >= start) & (player < start + len(dislike))
            rows = torch.as_tensor(player[mask] - start, device=self.device)
            cols = torch.as_tensor(game[mask], dtype=torch.long, device=self.device)
            result[mask] = torch.sigmoid(dislike[rows, cols]).cpu().numpy()
        return result
