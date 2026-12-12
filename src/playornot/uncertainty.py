"""Is the VAE's uncertainty real? Three checks on players the model never trained on.

1. Same players, more reviews shown: clouds should get narrower and predictions better.
2. Equally many reviews, different cloud widths: narrow clouds should be predicted better than wide ones.
3. After a few reviews, does the player's final spot land inside the cloud as often as the cloud claims?

Also recorded: how EASE and popularity do on the same players as check 2 (is a group harder for everyone?),
and whether the model's confidence in its top 20 matches how many of those games the player really reviewed.

Run from the project folder:  python -m playornot.uncertainty   (with src on PYTHONPATH)
It retrains the winning VAE from results/vae_tuning.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from playornot.baselines import EASE, Popularity
from playornot.data import build_group, load
from playornot.metrics import evaluate_ranking, player_weighted_auc
from playornot.run_autoencoder import CHECK_PLAYERS, MAX_EPOCHS, PATIENCE, evaluate, pick_best
from playornot.run_vae import VAE_SPACE
from playornot.vae import VAEModel

SHOWN = [1, 2, 3, 5, 8]   # every player has at least 8 visible reviews
FEW = 3


def show_only(thumbs, k, seed=0):
    """Keep k random reviews per player. With the same seed, a larger k only adds reviews to a smaller one."""
    rows = np.repeat(np.arange(thumbs.shape[0]), np.diff(thumbs.indptr))
    order = np.lexsort((np.random.default_rng(seed).random(thumbs.nnz), rows))
    position = np.empty(thumbs.nnz, np.int64)
    position[order] = np.arange(thumbs.nnz) - thumbs.indptr[rows[order]]
    keep = position < k
    indptr = np.concatenate([[0], np.cumsum(np.bincount(rows[keep], minlength=thumbs.shape[0]))])
    return sp.csr_matrix((thumbs.data[keep], thumbs.indices[keep], indptr), shape=thumbs.shape)


def narrow_and_wide(width, reviews):
    """Split players into the narrower and wider half *among players with equally many reviews*."""
    rank = pd.Series(width).groupby(reviews).rank(method="first").to_numpy()
    size = pd.Series(width).groupby(reviews).transform("size").to_numpy()
    half = size // 2
    return np.flatnonzero(rank <= half), np.flatnonzero(rank > size - half)


def landed_inside(centre, width, final_centre, final_width):
    """How often a player's final spot lies within 1 and 2 widths of the early cloud's centre.

    The final spot is itself a little uncertain, so the early cloud promises a spread of
    sqrt(width^2 - final_width^2). An honest model gives about 0.68 and 0.95.
    """
    spread = np.sqrt(np.maximum(width ** 2 - final_width ** 2, 1e-12))
    distance = np.abs(final_centre - centre) / spread
    return {"within_1": float((distance < 1).mean()), "within_2": float((distance < 2).mean())}


def confidence_and_hits(score_chunk, visible, hidden, k=20, chunk=4096):
    """Per player: the chance the model gives its top k new games, and the share of hidden games that are among them."""
    confidence, hits = [], []
    for start in range(0, visible.shape[0], chunk):
        seen = visible[start:start + chunk]
        scores = np.array(score_chunk(seen, start), dtype=np.float64)
        scores[seen.nonzero()] = -np.inf
        chance = np.exp(scores - scores.max(1, keepdims=True))
        chance /= chance.sum(1, keepdims=True)
        top = np.argpartition(-chance, k - 1, axis=1)[:, :k]
        truth = hidden[start:start + chunk].toarray() > 0
        confidence.append(np.take_along_axis(chance, top, 1).sum(1))
        hits.append(np.take_along_axis(truth, top, 1).sum(1) / truth.sum(1))
    return np.concatenate(confidence), np.concatenate(hits)


def recall_of(model, thumbs, group, players):
    """Recall@20 for some players, when the model is shown `thumbs`. Every visible game is excluded from the list."""
    part = thumbs[players]
    return evaluate_ranking(lambda rows, start: model.score(part[start:start + rows.shape[0]]), group.visible[players], group.hidden[players])["recall"]


def train_winner(root=Path("."), device=None):
    reviews, players, games = load(root)
    train, val = (build_group(reviews, players, split, len(games)) for split in ("train", "val"))
    tries = pd.read_csv(root / "results" / "vae_tuning.csv")
    settings = tries.loc[pick_best(tries), list(VAE_SPACE)].to_dict()
    model = VAEModel(**settings, epochs=MAX_EPOCHS, patience=PATIENCE, device=device)
    model.fit(train.visible_thumbs, check=lambda m: evaluate(m, val, CHECK_PLAYERS)["recall"], a_lot=train.visible_a_lot)
    return model, train, val


def main(root=Path(".")):
    model, train, val = train_winner(root)
    result = evaluate(model, val)
    print("retrained winner on validation:", {k: round(v, 4) for k, v in result.items()}, flush=True)
    everyone = np.arange(val.visible.shape[0])
    full_centre, full_width = model.encode(val.visible_thumbs)
    used = full_width.mean(0) < 0.9

    growth = []
    for k in [*SHOWN, None]:
        thumbs = val.visible_thumbs if k is None else show_only(val.visible_thumbs, k)
        growth.append({"reviews_shown": "all" if k is None else k, "cloud_width": float(model.encode(thumbs)[1][:, used].mean()),
                       "recall": recall_of(model, thumbs, val, everyone)})
    growth = pd.DataFrame(growth)
    print(growth.round(4).to_string(index=False), flush=True)

    reviews = np.diff(val.visible_thumbs.indptr)
    ease = EASE(pd.read_csv(root / "results" / "baseline_tuning.csv").query("method == 'EASE'").sort_values("val")["setting_reg"].iloc[-1]).fit(train.visible)
    popularity = Popularity().fit(train.visible)
    baseline = lambda other, players: evaluate_ranking(lambda rows, start: other.score(rows), val.visible[players], val.hidden[players])["recall"]
    halves = []
    for name, players in zip(("narrow", "wide"), narrow_and_wide(full_width[:, used].mean(1), reviews)):
        mine = np.isin(val.hidden_player, players)
        guesses = model.score_pairs(val.visible_thumbs, val.hidden_player, val.hidden_games)[mine]
        _, renumbered = np.unique(val.hidden_player[mine], return_inverse=True)
        halves.append({"clouds": name, "players": len(players), "reviews_shown": reviews[players].mean(), "cloud_width": full_width[players][:, used].mean(),
                       "recall": recall_of(model, val.visible_thumbs, val, players), "ease_recall": baseline(ease, players),
                       "popularity_recall": baseline(popularity, players), "auc": player_weighted_auc(renumbered, val.hidden_disliked[mine], guesses)})
    halves = pd.DataFrame(halves)
    print(halves.round(4).to_string(index=False), flush=True)

    centre, width = model.encode(show_only(val.visible_thumbs, FEW))
    inside = landed_inside(centre[:, used], width[:, used], full_centre[:, used], full_width[:, used])
    print(f"after {FEW} reviews, final spot inside the cloud:", inside, "| used dimensions", int(used.sum()))

    confidence, hits = confidence_and_hits(lambda rows, start: model.score(val.visible_thumbs[start:start + rows.shape[0]]), val.visible, val.hidden)
    fifths = pd.DataFrame({"confidence": confidence, "real_hits": hits}).groupby(pd.qcut(confidence, 5, labels=False)).mean()
    print(fifths.round(4).to_string(), flush=True)

    out = root / "results"
    fifths.to_csv(out / "uncertainty_confidence.csv", index_label="fifth")
    growth.to_csv(out / "uncertainty_growth.csv", index=False)
    halves.to_csv(out / "uncertainty_halves.csv", index=False)
    pd.DataFrame([{**inside, "used_dimensions": int(used.sum()), "reviews_shown": FEW}]).to_csv(out / "uncertainty_size.csv", index=False)


if __name__ == "__main__":
    main()
