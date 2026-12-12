"""Run the question experiment in three phases, in this order:

  python -m playornot.run_questions noise   how much scores move by luck alone (validation players)
  python -m playornot.run_questions tune    choose the jump setting of the nearest-then-jump rule (validation players)
  python -m playornot.run_questions test    the experiment itself, once, on test players
  python -m playornot.run_questions why     afterwards: what each strategy asked about (validation players)

(from the project folder, with src on PYTHONPATH)
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from playornot.baselines import EASE
from playornot.data import build_group, load
from playornot.metrics import player_weighted_auc, ranking_per_player
from playornot.questions import (Divisive, NearestThenJump, Pool, Popular, Random, Shrink, answers_after, paired_gap, play,
                                 similarity_of_games)
from playornot.run_autoencoder import CHECK_PLAYERS, MAX_EPOCHS, PATIENCE, evaluate, pick_best
from playornot.run_vae import VAE_SPACE
from playornot.vae import VAEModel

QUESTIONS, DECIDE_AT = 10, 5
MIN_REVIEWS, HIDDEN_SHARE = 20, 0.3
VAE_SEEDS, RANDOM_SEEDS = [0, 1, 2], [0, 1, 2, 3, 4]
STAYS = [0.1, 0.3, 0.5, 0.7, 0.9, (0.3, 0.7)]   # the pair is the paper's advice: look around first, then focus
OUT = Path("results")


def learning_curve(brain, pool, order, hidden, steps=QUESTIONS):
    """Recall@20 per player after 0, 1, ... questions. brain(answers) gives a play score for every game.

    The games a player could be asked about are never recommended, asked or not, so every step is judged on the same list.
    """
    askable = answers_matrix(pool)
    curve = []
    for step in range(steps + 1):
        answers = answers_after(pool, order, step)
        scores = brain(answers)
        curve.append(ranking_per_player(lambda rows, start: scores[start:start + rows.shape[0]], askable, hidden)["recall"])
    return np.array(curve)


def answers_matrix(pool):
    """A 1 for every game the player can be asked about."""
    return sp.csr_matrix((np.ones(len(pool.cols), np.float32), pool.cols, pool.indptr), shape=pool.shape)


def verdict(gaps, margin):
    """A win needs the average gap to exceed the noise margin, and every trained VAE to be clearly above zero."""
    return "win" if np.mean([g["gap"] for g in gaps]) > margin and all(g["low"] > 0 for g in gaps) else "tie"


class Setup:
    """The players, the trained models and the strategies. Everything learned comes from training players."""

    def __init__(self, split):
        reviews, players, games = load()
        self.train, val = (build_group(reviews, players, s, len(games)) for s in ("train", "val"))
        self.group = build_group(reviews, players, split, len(games), HIDDEN_SHARE, MIN_REVIEWS)
        self.pool = Pool(self.group.visible_thumbs)
        tries = pd.read_csv(OUT / "vae_tuning.csv")
        settings = tries.loc[pick_best(tries), list(VAE_SPACE)].to_dict()
        self.vaes = []
        for seed in VAE_SEEDS:
            model = VAEModel(**settings, epochs=MAX_EPOCHS, patience=PATIENCE, seed=seed)
            model.fit(self.train.visible_thumbs, check=lambda m: evaluate(m, val, CHECK_PLAYERS)["recall"], a_lot=self.train.visible_a_lot)
            self.vaes.append(model)
            print(f"trained VAE {seed}, best epoch {model.best_epoch}", flush=True)
        tuned = pd.read_csv(OUT / "baseline_tuning.csv").query("method == 'EASE'").sort_values("val")["setting_reg"].iloc[-1]
        self.ease = EASE(tuned).fit(self.train.visible)
        self.counts = np.asarray(self.train.visible.sum(0)).ravel()
        self.dislike_rate = np.asarray(self.train.visible_thumbs.sum(0)).ravel() / self.counts
        self.similarity = similarity_of_games(self.train.visible)
        print(f"{self.pool.shape[0]:,} {split} players", flush=True)

    def curve(self, brain, strategy):
        order = play(strategy, self.pool, QUESTIONS)
        return learning_curve(brain, self.pool, order, self.group.hidden), order

    def ease_brain(self, answers):
        known = answers.copy()
        known.data = np.ones_like(known.data)
        return self.ease.score(known)

    def thumbs_auc(self, vae, order):
        answers = answers_after(self.pool, order, DECIDE_AT)
        guesses = vae.score_pairs(answers, self.group.hidden_player, self.group.hidden_games)
        return player_weighted_auc(self.group.hidden_player, self.group.hidden_disliked, guesses)


def noise():
    """Two sources of luck, both at the deciding step: which random questions came up, and which VAE was trained."""
    s = Setup("val")
    curves = {(v, r): s.curve(vae.score, Random(r))[0][DECIDE_AT] for v, vae in enumerate(s.vaes) for r in RANDOM_SEEDS}
    scores = pd.Series({key: c.mean() for key, c in curves.items()}).unstack()
    by_questions = [abs(curves[v, a].mean() - curves[v, b].mean()) for v in VAE_SEEDS for a, b in itertools.combinations(RANDOM_SEEDS, 2)]
    by_training = [abs(curves[a, r].mean() - curves[b, r].mean()) for r in RANDOM_SEEDS for a, b in itertools.combinations(VAE_SEEDS, 2)]
    pair = paired_gap(curves[0, 0], curves[0, 1])
    first = curves[0, 0]
    result = {"recall_after_5_random_questions": float(scores.to_numpy().mean()), "largest_gap_same_strategy_other_random_questions": max(by_questions),
              "largest_gap_same_questions_other_trained_vae": max(by_training), "half_width_of_95_range_same_players": (pair["high"] - pair["low"]) / 2,
              "half_width_of_95_range_different_players": float(1.96 * np.sqrt(2) * first.std() / np.sqrt(len(first))), "players": len(first)}
    print(scores.round(5).to_string()); print(json.dumps(result, indent=1))
    (OUT / "questions_noise.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")


def tune():
    s = Setup("val")
    rows = []
    for stay in STAYS:
        scores = [s.curve(vae.score, NearestThenJump(s.similarity, s.counts, stay))[0][DECIDE_AT].mean() for vae in s.vaes]
        rows.append({"stay": json.dumps(stay), "recall_after_5": np.mean(scores), **{f"vae_{i}": x for i, x in enumerate(scores)}})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "questions_tuning.csv", index=False)


def tuned_stay():
    tuned = pd.read_csv(OUT / "questions_tuning.csv")
    stay = json.loads(tuned.loc[tuned["recall_after_5"].idxmax(), "stay"])
    return tuple(stay) if isinstance(stay, list) else stay


def why():
    """After 5 questions: how small is the cloud, how far is its centre from the player's final spot, and what was asked?"""
    s = Setup("val")
    pool, vae, popularity = s.pool, s.vaes[0], np.log(s.counts)
    final, _ = vae.encode(s.group.visible_thumbs)
    own = np.bincount(pool.rows, popularity[pool.cols]) / np.diff(pool.indptr)
    strategies = {"Random": Random(0), "Popular": Popular(s.counts), "Popular and divisive": Divisive(s.counts, s.dislike_rate),
                  "Nearest, then jump": NearestThenJump(s.similarity, s.counts, tuned_stay()), "VAE's choice": Shrink(vae)}
    rows = [{"strategy": "(all the player's older games)", "typical_reviews_of_asked_games": np.exp(own.mean()), "share_disliked": pool.disliked.mean()}]
    for name, strategy in strategies.items():
        order = play(strategy, pool, DECIDE_AT)
        asked = pool.cols[order]
        centre, width = vae.encode(answers_after(pool, order, DECIDE_AT))
        alike = np.mean([s.similarity[asked[:, i], asked[:, j]] for i, j in itertools.combinations(range(DECIDE_AT), 2)], axis=0)
        rows.append({"strategy": name, "typical_width": np.exp(np.log(width).mean()), "distance_to_final_spot": np.sqrt(((centre - final) ** 2).sum(1)).mean(),
                     "typical_reviews_of_asked_games": np.exp(popularity[asked].mean()), "similarity_of_asked_games": alike.mean(), "share_disliked": pool.disliked[order].mean()})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "questions_why.csv", index=False)
    print(table.round(4).to_string(index=False))


def test():
    margin = json.loads((OUT / "questions_rule.json").read_text())["margin"]
    s = Setup("test")
    fixed = {"Popular": Popular(s.counts), "Popular and divisive": Divisive(s.counts, s.dislike_rate),
             "Nearest, then jump": NearestThenJump(s.similarity, s.counts, tuned_stay())}
    curves, thumbs = {}, {}
    for v, vae in enumerate(s.vaes):
        for name, strategy in {**fixed, "VAE's choice": Shrink(vae)}.items():
            curves[name, v], order = s.curve(vae.score, strategy)
            thumbs[name, v] = s.thumbs_auc(vae, order)
        runs = [s.curve(vae.score, Random(r)) for r in RANDOM_SEEDS]
        curves["Random", v], thumbs["Random", v] = np.mean([c for c, _ in runs], axis=0), np.mean([s.thumbs_auc(vae, o) for _, o in runs])
        print(f"VAE {v}:", {n: round(float(c[DECIDE_AT].mean()), 4) for (n, w), c in curves.items() if w == v}, flush=True)

    names = ["Random", "Popular", "Popular and divisive", "Nearest, then jump", "VAE's choice"]
    lines = pd.DataFrame({n: np.mean([curves[n, v].mean(1) for v in VAE_SEEDS], axis=0) for n in names})
    lines["EASE, random questions"] = np.mean([s.curve(s.ease_brain, Random(r))[0].mean(1) for r in RANDOM_SEEDS], axis=0)
    lines["EASE, popular questions"] = s.curve(s.ease_brain, fixed["Popular"])[0].mean(1)
    lines.loc[0, ["EASE, random questions", "EASE, popular questions"]] = np.nan   # EASE has nothing to say before the first answer
    lines.to_csv(OUT / "questions_curves.csv", index_label="questions")
    print(lines.round(4).to_string())

    pairs = []
    for a, b in itertools.combinations(sorted(names, key=lambda n: -lines.loc[DECIDE_AT, n]), 2):
        gaps = [paired_gap(curves[a, v][DECIDE_AT], curves[b, v][DECIDE_AT]) for v in VAE_SEEDS]
        pairs.append({"better": a, "other": b, "gap": np.mean([g["gap"] for g in gaps]), "lowest_95": min(g["low"] for g in gaps), "verdict": verdict(gaps, margin)})
    pd.DataFrame(pairs).to_csv(OUT / "questions_pairs.csv", index=False)
    print(pd.DataFrame(pairs).round(4).to_string(index=False))
    second = pd.Series({n: np.mean([thumbs[n, v] for v in VAE_SEEDS]) for n in names}, name="thumbs_auc_after_5")
    second.to_csv(OUT / "questions_thumbs.csv", index_label="strategy")
    print(second.round(4).to_string())


if __name__ == "__main__":
    {"noise": noise, "tune": tune, "test": test, "why": why}[sys.argv[1]]()
