"""Can the VAE warn you about games you will sink hours into and still hate? Three phases, in this order:

  python -m playornot.run_hate_play tune    tune the counting baselines (validation players)
  python -m playornot.run_hate_play noise   train 3 VAEs and measure how much scores move by luck (validation players)
  python -m playornot.run_hate_play test    the comparison itself, once, on test players

(from the project folder, with src on PYTHONPATH)
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from playornot.data import build_group, load
from playornot.hate_play import HateAverages, player_draws, within_game_auc
from playornot.run_autoencoder import CHECK_PLAYERS, MAX_EPOCHS, PATIENCE, evaluate, pick_best
from playornot.run_questions import verdict
from playornot.run_vae import VAE_SPACE
from playornot.vae import VAEModel

TRIALS, SEEDS, DRAWS = 10, [0, 1, 2], 500
OUT, MODELS = Path("results"), Path("checkpoints")


def _weight(player, times):
    """Every player counts the same, times how often they were drawn."""
    return times / np.bincount(player)[player]


MEASURES = {
    "pr_auc": lambda player, game, hate, score, times: average_precision_score(hate, score, sample_weight=_weight(player, times)),
    "within_game": lambda player, game, hate, score, times: within_game_auc(game, hate, score, times),
}


def gap_range(measure, player, game, hate, a, b, draws=DRAWS):
    """How far model a is ahead of model b, with the 95% range from redrawing the players."""
    lead = lambda times: measure(player, game, hate, a, times) - measure(player, game, hate, b, times)
    redrawn = [lead(times) for times in player_draws(player, draws)]
    low, high = np.percentile(redrawn, [2.5, 97.5])
    return {"gap": float(lead(np.ones(len(player)))), "low": float(low), "high": float(high)}


class Setup:
    def __init__(self, split):
        self.reviews, self.players, self.games = load()
        self.train, self.group = (build_group(self.reviews, self.players, s, len(self.games)) for s in ("train", split))
        g = self.group
        self.player, self.game, self.hate = g.hidden_player, g.hidden_games, g.hidden_disliked * g.hidden_a_lot
        self.once = np.ones(len(self.player))

    def measure(self, score):
        return {name: float(m(self.player, self.game, self.hate, score, self.once)) for name, m in MEASURES.items()}

    def averages(self, peek, **priors):
        model = HateAverages(**priors, peek=peek).fit(self.train.visible_thumbs, self.train.visible_a_lot)
        return model.score_pairs(self.group.visible_thumbs, self.player, self.game, self.group.visible_a_lot if peek else None)

    def hate_rate(self, prior):
        """The game's own share of hate-play, the same warning for everyone."""
        t = self.train
        hate, count = np.bincount(t.visible.indices, t.visible_thumbs.data * t.visible_a_lot.data, len(self.games)), np.bincount(t.visible.indices, minlength=len(self.games))
        return ((hate + prior * hate.sum() / count.sum()) / (count + prior))[self.game]

    def vae_scores(self, seed):
        model = torch.load(MODELS / f"hate_vae_{seed}.pt", weights_only=False)
        return model.score_hate_pairs(self.group.visible_thumbs, self.player, self.game)


def tune():
    s, rng, rows = Setup("val"), np.random.default_rng(0), []
    draw = lambda: float(np.exp(rng.uniform(0, np.log(1000))))   # 1 to 1,000 extra average reviews
    for name in ("Averages", "Averages, peeking at hours", "Game's own rate"):
        for _ in range(TRIALS):
            priors = {"game_prior": draw()} if name == "Game's own rate" else {"game_prior": draw(), "player_prior": draw(), "a_lot_prior": draw()}
            score = s.hate_rate(priors["game_prior"]) if name == "Game's own rate" else s.averages("peeking" in name, **priors)
            rows.append({"method": name, **priors, **s.measure(score)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "hate_play_tuning.csv", index=False)
    print(table.sort_values("pr_auc", ascending=False).groupby("method").head(2).round(4).to_string(index=False))


def noise():
    s = Setup("val")
    tries = pd.read_csv(OUT / "vae_tuning.csv")
    settings = tries.loc[pick_best(tries), list(VAE_SPACE)].to_dict()
    MODELS.mkdir(exist_ok=True)
    for seed in SEEDS:
        model = VAEModel(**settings, epochs=MAX_EPOCHS, patience=PATIENCE, seed=seed)
        model.fit(s.train.visible_thumbs, check=lambda m: evaluate(m, s.group, CHECK_PLAYERS)["recall"], a_lot=s.train.visible_a_lot)
        torch.save(model, MODELS / f"hate_vae_{seed}.pt")
    scores = {seed: s.vae_scores(seed) for seed in SEEDS}
    result = {}
    for name, m in MEASURES.items():
        each = [float(m(s.player, s.game, s.hate, scores[v], s.once)) for v in SEEDS]
        ranges = [gap_range(m, s.player, s.game, s.hate, scores[a], scores[b]) for a, b in itertools.combinations(SEEDS, 2)]
        result[name] = {"vaes": each, "largest_gap_between_trained_vaes": max(each) - min(each),
                        "largest_half_width_from_redrawing_players": max((r["high"] - r["low"]) / 2 for r in ranges)}
    print(json.dumps(result, indent=1))
    (OUT / "hate_play_noise.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")


def rivals(s):
    """Every counting baseline with its best setting from validation players."""
    best = pd.read_csv(OUT / "hate_play_tuning.csv").sort_values("pr_auc").groupby("method").last()
    priors = lambda name: best.loc[name, ["game_prior", "player_prior", "a_lot_prior"]].to_dict()
    return {"Game's own rate": s.hate_rate(best.loc["Game's own rate", "game_prior"]), "Averages": s.averages(False, **priors("Averages")),
            "Averages, peeking at hours": s.averages(True, **priors("Averages, peeking at hours"))}


def test():
    margins = json.loads((OUT / "hate_play_rule.json").read_text())
    s = Setup("test")
    simple, vaes = rivals(s), [s.vae_scores(seed) for seed in SEEDS]

    def row(name, scores):
        flagged = [s.hate[np.argsort(-x)[:len(x) // 100]].mean() for x in scores]
        roc = [roc_auc_score(s.hate, x, sample_weight=_weight(s.player, s.once)) for x in scores]
        measured = pd.DataFrame([s.measure(x) for x in scores]).mean().to_dict()
        return {"method": name, **measured, "roc_auc": np.mean(roc), "right_in_top_1_percent": np.mean(flagged)}

    table = pd.DataFrame([row("VAE (mean of 3)", vaes)] + [row(name, [x]) for name, x in simple.items()])
    table.to_csv(OUT / "hate_play.csv", index=False)
    guess = np.average(s.hate, weights=_weight(s.player, s.once))
    print(f"{len(s.hate):,} hidden reviews, {s.hate.sum():,} hate-play. Guessing: PR-AUC {guess:.4f}, within game 0.5"); print(table.round(4).to_string(index=False))

    leads = []
    for (rival, score), (name, m) in itertools.product(simple.items(), MEASURES.items()):
        gaps = [gap_range(m, s.player, s.game, s.hate, v, score) for v in vaes]
        leads.append({"rival": rival, "measure": name, "vae_lead": np.mean([g["gap"] for g in gaps]), "lowest_95": min(g["low"] for g in gaps),
                      "verdict": verdict(gaps, margins[name])})
    leads = pd.DataFrame(leads)
    leads.to_csv(OUT / "hate_play_leads.csv", index=False)
    print(leads.round(4).to_string(index=False))

    chance = vaes[0]
    fifths = pd.DataFrame({"promised": chance, "real": s.hate}).groupby(pd.qcut(chance, 5, labels=False)).mean()
    fifths.to_csv(OUT / "hate_play_promises.csv", index_label="fifth")
    print(fifths.round(4).to_string())
    examples(s, chance).to_csv(OUT / "hate_play_examples.csv", index=False)


def examples(s, chance, wanted=10):
    """The VAE's strongest warnings, one per player and one per game, with what really happened. Not picked by hand."""
    ids = s.players.index[s.players["split"] == "test"].to_numpy()
    hours = s.reviews.set_index(["player", "game"])["hours"]
    titles, rows, seen_players, seen_games = s.games["title"], [], set(), set()
    for i in np.argsort(-chance):
        player, game = s.player[i], s.game[i]
        if player in seen_players or game in seen_games:
            continue
        seen_players.add(player), seen_games.add(game)
        past = s.group.visible_thumbs[player]
        names = lambda down: ", ".join(titles[past.indices[(past.data > 0.5) == down]].head(4))
        rows.append({"warned_about": titles[game], "chance": chance[i], "disliked": bool(s.group.hidden_disliked[i]), "hours": float(hours[(ids[player], game)]),
                     "a_lot_for_this_game": s.games["hour_limit"][game], "hate_play": bool(s.hate[i]), "some_past_likes": names(False), "some_past_dislikes": names(True)})
        if len(rows) == wanted:
            break
    return pd.DataFrame(rows)


if __name__ == "__main__":
    {"tune": tune, "noise": noise, "test": test}[sys.argv[1]]()
