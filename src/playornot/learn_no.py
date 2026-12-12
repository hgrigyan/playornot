"""Teach a trained VAE what "I haven't played it" says about a player.

The VAE itself stays frozen. A small extra part learns which way each "no" should move the player's cloud, and is
scored on the player's games that were not shown. Without a "no" the cloud does not move at all.

The data has no refusals, so a "no" here is a game the page asks about that the player never reviewed.
"""
import copy

import numpy as np
import torch
from torch import nn

from playornot.vae import vae_input

MOST_SHOWN, MOST_NO = 10, 8
NO_PER_KNOWN = 3   # with few known games, many "no"s must not push the cloud around: at most 3 count per known game


def most_no(known):
    """How many "no"s may push at full strength, for players of whom we know this many games. One row per player."""
    return (known * NO_PER_KNOWN).clamp(max=MOST_NO).float()[:, None]


class NoStep(nn.Module):
    """Every game has a learned direction. With surprise=True, a "no" counts more if the VAE expected the game to be played."""

    def __init__(self, typical, latent, surprise):
        super().__init__()
        self.direction = nn.Parameter(torch.zeros(len(typical), latent))
        self.surprise = nn.Parameter(torch.tensor([0.0, 1.0])) if surprise else None
        self.register_buffer("typical", typical)   # log chance of each game for a player we know nothing about

    def forward(self, centre, no, given, log_play=None, most=MOST_NO):
        """no: one row of games per player. given: which of them count. most: how many may push at full strength."""
        weight = given.float()
        weight = weight * (most / weight.sum(1, keepdim=True).clamp(min=1e-6)).clamp(max=1)   # more than `most` push no harder
        if self.surprise is not None:
            more_than_usual = log_play.gather(1, no) - self.typical[no]
            weight = weight * 2 * torch.sigmoid(self.surprise[0] + self.surprise[1] * more_than_usual)
        return centre + (weight[:, :, None] * self.direction[no]).sum(1)


def split_shown(rows, n_rows, generator):
    """Show each player 1 to MOST_SHOWN of their reviews at random, always keeping at least one to be guessed."""
    device = rows.device
    total = torch.bincount(rows, minlength=n_rows)
    wanted = torch.randint(1, MOST_SHOWN + 1, (n_rows,), generator=generator, device=device)
    wanted = torch.minimum(wanted, total - 1)
    order = torch.argsort(rows + torch.rand(len(rows), generator=generator, device=device, dtype=torch.float64))
    first = torch.cumsum(total, 0) - total
    place = torch.empty_like(rows)
    place[order] = torch.arange(len(rows), device=device) - first[rows[order]]
    return place < wanted[rows]


def pick_no(reviewed, closeness, how_many, generator, most=MOST_NO):
    """Up to `how_many` askable games per player that they never reviewed. Rows alternate: close to what was shown, or random.

    reviewed:  players x askable games, True where the player has a review
    closeness: the same shape, how close each askable game is to the shown games
    Returns places in the list of askable games, and which of them count.
    """
    luck = torch.rand(closeness.shape, generator=generator, device=closeness.device)
    close = torch.arange(len(closeness), device=closeness.device) % 2 == 0
    score = torch.where(close[:, None], closeness * (0.5 + 0.5 * luck), luck).masked_fill(reviewed, -torch.inf)
    top = score.topk(most, dim=1)
    return top.indices, (torch.arange(most, device=score.device) < how_many[:, None]) & torch.isfinite(top.values)


def closeness_to_shown(rows, cols, n_rows, similar):
    """For each player, how close every askable game is to the closest game shown. similar: all games x askable games."""
    out = torch.zeros(n_rows, similar.shape[1], device=similar.device)
    return out.scatter_reduce_(0, rows[:, None].expand(-1, similar.shape[1]), similar[cols], "amax")


def shown_as_list(rows, cols, shown, n_rows, most=MOST_SHOWN):
    """The shown games, one row per player, and which places are filled."""
    rows, cols = rows[shown], cols[shown]
    total = torch.bincount(rows, minlength=n_rows)
    place = torch.arange(len(rows), device=rows.device) - (torch.cumsum(total, 0) - total)[rows]
    games, given = torch.zeros(n_rows, most, dtype=torch.long, device=rows.device), torch.zeros(n_rows, most, dtype=torch.bool, device=rows.device)
    games[rows, place], given[rows, place] = cols, True
    return games, given


class Learner:
    def __init__(self, model, askable, similar):
        """model: a trained VAEModel. askable: the games the page asks about. similar: all games x askable games."""
        self.model, self.net, self.device = model, copy.deepcopy(model.net).eval().requires_grad_(False), model.device
        self.askable = torch.as_tensor(np.asarray(askable), dtype=torch.long, device=self.device)
        self.similar = torch.as_tensor(similar, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            nobody = self.net.encode(torch.zeros(1, 3 * self.net.n_games + 1, device=self.device))[0]
            self.typical = torch.log_softmax(self.net.decode(nobody)[0], 1)[0]

    def centre(self, rows, cols, disliked, n_rows):
        unknown = torch.zeros(len(rows), dtype=torch.bool, device=self.device)
        return self.net.encode(vae_input(rows, cols, disliked, unknown, n_rows, self.net.n_games)[0])[0]

    def play(self, centre):
        return self.net.decode(centre)[0]

    def moved(self, step, centre, no, given, most=MOST_NO):
        log_play = torch.log_softmax(self.play(centre), 1) if step.surprise is not None else None
        return step(centre, no, given, log_play, most)

    def loss(self, step, rows, cols, disliked, n_rows, generator, control=False):
        """How badly the games that were not shown are guessed. Shown games and "no"s can't be suggested, so they are left out.

        control: let the step learn from the shown games instead of the "no"s, to see what the "no"s themselves add.
        """
        shown = split_shown(rows, n_rows, generator)
        with torch.no_grad():
            centre = self.centre(rows[shown], cols[shown], disliked[shown], n_rows)
            reviewed = torch.zeros(n_rows, self.net.n_games, dtype=torch.bool, device=self.device)
            reviewed[rows, cols] = True
            close = closeness_to_shown(rows[shown], cols[shown], n_rows, self.similar)
            how_many = torch.randint(1, MOST_NO + 1, (n_rows,), generator=generator, device=self.device)
            place, given = pick_no(reviewed[:, self.askable], close, how_many, generator)
            no = self.askable[place]
        score = self.play(self.moved(step, centre, *((*shown_as_list(rows, cols, shown, n_rows), MOST_SHOWN) if control else (no, given))))
        out = torch.zeros_like(score, dtype=torch.bool)
        out[rows[shown], cols[shown]] = True
        at = torch.arange(n_rows, device=self.device)[:, None].expand_as(no)
        out[at[given], no[given]] = True
        log_chance = torch.log_softmax(score.masked_fill(out, -torch.inf), 1)[rows[~shown], cols[~shown]]
        left = torch.bincount(rows[~shown], minlength=n_rows)
        return -(log_chance / left[rows[~shown]]).sum() / n_rows

    def fit(self, thumbs, surprise, lr, weight_decay, epochs, batch=2000, seed=0, check=None, control=False):
        """Train on the players in `thumbs` with at least 2 reviews. Keeps the epoch with the best check(step)."""
        torch.manual_seed(seed)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        step = NoStep(self.typical, self.net.latent, surprise).to(self.device)
        optimiser = torch.optim.AdamW(step.parameters(), lr=lr, weight_decay=weight_decay)
        thumbs = thumbs[np.diff(thumbs.indptr) >= 2]
        best, best_state = -np.inf if check is None else check(step), {k: v.clone() for k, v in step.state_dict().items()}
        history = [best]
        for _ in range(epochs):
            order = torch.randperm(thumbs.shape[0], generator=generator, device=self.device).cpu().numpy()
            for start in range(0, len(order), batch):
                part = thumbs[order[start:start + batch]]
                rows = torch.as_tensor(np.repeat(np.arange(part.shape[0]), np.diff(part.indptr)), device=self.device)
                cols = torch.as_tensor(part.indices, dtype=torch.long, device=self.device)
                loss = self.loss(step, rows, cols, torch.as_tensor(part.data, device=self.device), part.shape[0], generator, control)
                optimiser.zero_grad()
                loss.backward()
                optimiser.step()
            mark = np.inf if check is None else check(step)
            history.append(mark)
            if mark > best or check is None:
                best, best_state = mark, {k: v.clone() for k, v in step.state_dict().items()}
        step.load_state_dict(best_state)
        return step.eval(), history
