"""A plain autoencoder: squeeze a player's reviews into a few numbers, then rebuild them.

Input  = liked games + disliked games + how many reviews were shown
Middle = `latent` numbers that summarise the player's taste
Output = for every game, a "will you play it?" score and a "will you give it a thumbs down?" score

The thumbs-down guess starts from the plain averages baseline (how often this game is disliked,
how critical this player is) and the network only learns a correction on top, from taste.

During training some reviews are hidden at random, and the model must rebuild all of them.
That is how it learns to predict games it cannot see.
"""
import copy
import math

import numpy as np
import torch
from torch import nn

from playornot.time_features import recency_weights

GAME_PRIOR = 20     # a game's dislike rate is pulled towards the overall rate as if it had 20 extra average reviews
PLAYER_PRIOR = 5    # the same for a player, with 5 extra reviews


class Reviews:
    """All players' reviews kept on the GPU, so that batches are cut there instead of on the CPU."""

    def __init__(self, thumbs, device, weights=None):
        self.shape = thumbs.shape
        self.indptr = torch.as_tensor(thumbs.indptr, dtype=torch.long, device=device)
        self.indices = torch.as_tensor(thumbs.indices, dtype=torch.long, device=device)
        self.data = torch.as_tensor(thumbs.data, dtype=torch.float32, device=device)
        self.weights = None if weights is None else torch.as_tensor(weights, dtype=torch.float32, device=device)

    def entries(self, players):
        """For the given players: each review's row in the batch, and where it is stored."""
        starts = self.indptr[players]
        lengths = self.indptr[players + 1] - starts
        rows = torch.repeat_interleave(torch.arange(len(players), device=starts.device), lengths)
        first = torch.cumsum(lengths, 0) - lengths
        return rows, starts[rows] + torch.arange(len(rows), device=starts.device) - first[rows]

    def batch(self, players):
        """For the given players: each review's row in the batch, its game, 1 if it was a thumbs down, and its weight."""
        rows, entry = self.entries(players)
        weight = torch.ones(len(rows), device=rows.device) if self.weights is None else self.weights[entry]
        return rows, self.indices[entry], self.data[entry], weight


def _weights(ages, half_life):
    return None if ages is None else recency_weights(ages.data, half_life)


def _as_batch(thumbs, device, weights=None):
    return Reviews(thumbs, device, weights).batch(torch.arange(thumbs.shape[0], device=device))


def build_input(rows, cols, disliked, weight, n_rows, n_games, hide=0.0, generator=None):
    """Turn reviews into the model's input. Also returns, per player, how many reviews and dislikes were shown.

    Each shown review puts its weight (1, or less for older reviews) in the liked or the disliked half.
    Each player's weights are then scaled to length 1, so players with many reviews do not get bigger inputs.
    The last column is log(1 + number shown).
    """
    if hide > 0:
        keep = torch.rand(len(cols), generator=generator, device=cols.device) >= hide
        rows, cols, disliked, weight = rows[keep], cols[keep], disliked[keep], weight[keep]
    shown = torch.bincount(rows, minlength=n_rows).float()
    length = torch.sqrt(torch.bincount(rows, weights=weight ** 2, minlength=n_rows))
    x = torch.zeros(n_rows, 2 * n_games + 1, device=cols.device)
    x[rows, cols + n_games * (disliked > 0.5)] = weight / length[rows]
    x[:, -1] = torch.log1p(shown)
    return x, shown, torch.bincount(rows, weights=disliked, minlength=n_rows)


def make_input(thumbs, hide, generator=None, device="cpu", ages=None, half_life=np.inf):
    """build_input for a sparse matrix of thumbs (1 = thumbs down, 0 = thumbs up), with optional ages in days."""
    return build_input(*_as_batch(thumbs, device, _weights(ages, half_life)), thumbs.shape[0], thumbs.shape[1], hide, generator)[0]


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
    return batch_losses(play_logits, thumb_logits, *_as_batch(target, play_logits.device)[:3])


class Network(nn.Module):
    """Dropout switches off a random share of the middle layer in training, so the model cannot memorise."""

    def __init__(self, n_games, hidden, latent, dropout=0.0):
        super().__init__()
        self.n_games = n_games
        self.encoder = nn.Sequential(nn.Linear(2 * n_games + 1, hidden), nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, hidden), nn.Tanh(), nn.Dropout(dropout), nn.Linear(hidden, 2 * n_games))

    def forward(self, x):
        out = self.decoder(self.encoder(x))
        return out[:, :self.n_games], out[:, self.n_games:]


class AutoencoderModel:
    def __init__(self, hidden, latent, hide, lr, like_weight, epochs, dropout=0.0, weight_decay=0.0, half_life=np.inf,
                 batch=512, patience=3, seed=0, device=None):
        self.hidden, self.latent, self.hide, self.lr, self.half_life = int(hidden), int(latent), hide, lr, half_life
        self.dropout, self.weight_decay = dropout, weight_decay
        self.like_weight, self.epochs, self.batch, self.patience, self.seed = like_weight, int(epochs), int(batch), patience, seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def fit(self, thumbs, check=None, ages=None):
        """Train on the players in `thumbs`. check(model) returns a score to maximise after each epoch (early stopping).

        ages: days between each review and the player's last review, for recency weighting.
        """
        torch.manual_seed(self.seed)
        generator = torch.Generator(device=self.device).manual_seed(self.seed)
        self.reviews, (n_players, n_games) = Reviews(thumbs, self.device, _weights(ages, self.half_life)), thumbs.shape
        self._learn_averages(thumbs)
        self.net = self._network(n_games).to(self.device)
        on_gpu = self.device.startswith("cuda")
        torch.backends.cuda.matmul.allow_tf32 = on_gpu   # faster GPU matrix maths, with slightly less precision
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay, fused=on_gpu)
        best, waited, self.best_epoch, self.epochs_run, best_state = -np.inf, 0, 0, 0, None
        for epoch in range(1, self.epochs + 1):
            self.net.train()
            order = torch.randperm(n_players, generator=generator, device=self.device)
            for start in range(0, n_players, self.batch):
                progress = epoch - 1 + start / n_players   # in epochs, used by the VAE to phase in its KL term
                loss = self._training_loss(order[start:start + self.batch], generator, progress)
                optimiser.zero_grad()
                loss.backward()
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
        del self.reviews
        return self

    def _network(self, n_games):
        return Network(n_games, self.hidden, self.latent, self.dropout)

    def _training_loss(self, players, generator, progress):
        """Show the players' reviews with some hidden, and score the rebuild of all of them."""
        rows, cols, disliked, weight = self.reviews.batch(players)
        play, dislike = self._forward(rows, cols, disliked, weight, len(players), self.hide, generator)
        play_loss, thumbs_loss = batch_losses(play, dislike, rows, cols, disliked)
        return play_loss + self.like_weight * thumbs_loss

    def _learn_averages(self, thumbs):
        """How often each game is disliked by training players, pulled towards the overall rate."""
        self.base_rate = float(thumbs.data.mean())
        disliked = np.bincount(thumbs.indices, thumbs.data, thumbs.shape[1])
        reviews = np.bincount(thumbs.indices, minlength=thumbs.shape[1])
        rate = (disliked + GAME_PRIOR * self.base_rate) / (reviews + GAME_PRIOR)
        self.game_logit = torch.as_tensor(np.log(rate / (1 - rate)), dtype=torch.float32, device=self.device)

    def _forward(self, rows, cols, disliked, weight, n_rows, hide=0.0, generator=None):
        """Play scores, and thumbs-down scores = averages baseline + the network's taste correction."""
        x, shown, shown_disliked = build_input(rows, cols, disliked, weight, n_rows, len(self.game_logit), hide, generator)
        play, correction = self.net(x)
        return play, correction + self._averages(shown, shown_disliked)

    def _averages(self, shown, shown_disliked):
        """The averages baseline in log-odds: game effect + player effect (from the player's shown thumbs)."""
        player_rate = (shown_disliked + PLAYER_PRIOR * self.base_rate) / (shown + PLAYER_PRIOR)
        player_effect = torch.log(player_rate / (1 - player_rate)) - math.log(self.base_rate / (1 - self.base_rate))
        return self.game_logit + player_effect[:, None]

    def _predict(self, part, weights):
        """Outputs for a batch of players: (play scores, thumbs-down log-odds, ...)."""
        return self._forward(*_as_batch(part, self.device, weights), part.shape[0])

    @torch.no_grad()
    def _outputs(self, thumbs, ages=None):
        self.net.eval()
        for start in range(0, thumbs.shape[0], self.batch):
            part = thumbs[start:start + self.batch]
            weights = None if ages is None else _weights(ages[start:start + self.batch], self.half_life)
            yield start, self._predict(part, weights)

    def score(self, thumbs, ages=None):
        """Play scores for every game (higher = more likely to be reviewed next)."""
        return np.vstack([outputs[0].cpu().numpy() for _, outputs in self._outputs(thumbs, ages)])

    def score_pairs(self, thumbs, player, game, ages=None):
        """Chance of a thumbs down for each (player, game) pair. player numbers are rows of `thumbs`."""
        return self._chance(1, thumbs, player, game, ages)

    def _chance(self, output, thumbs, player, game, ages):
        """Turn one output (log-odds for every game) into chances for the given (player, game) pairs."""
        result = np.empty(len(player), np.float32)
        for start, outputs in self._outputs(thumbs, ages):
            logits = outputs[output]
            mask = (player >= start) & (player < start + len(logits))
            rows = torch.as_tensor(player[mask] - start, device=self.device)
            cols = torch.as_tensor(game[mask], dtype=torch.long, device=self.device)
            result[mask] = torch.sigmoid(logits[rows, cols]).cpu().numpy()
        return result
