"""Can the VAE learn from "I haven't played it"? Two phases, in this order:

  python -m playornot.run_learn_no tune    try settings on validation players, then train the chosen ones for all 3 VAEs
  python -m playornot.run_learn_no test    the comparison itself, once, on test players

(from the project folder, with src on PYTHONPATH; needs the VAEs made by `run_hate_play noise`)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from playornot.data import build_group, load
from playornot.export_web import askable_games
from playornot.learn_no import Learner, NoStep, closeness_to_shown, most_no
from playornot.metrics import player_weighted_auc, player_weighted_pr_auc
from playornot.questions import similarity_of_games

OUT, MODELS, SEEDS, KNOWN, EPOCHS = Path("results"), Path("checkpoints"), [0, 1, 2], 5, 4
SITUATIONS = {"3 close": (3, True), "1 close": (1, True), "8 close": (8, True), "3 random": (3, False)}   # the first is the main one
SETTINGS = [{"surprise": s, "lr": lr, "weight_decay": wd} for s in (False, True) for lr in (1e-3, 3e-3) for wd in (0.01, 1.0)]
LEAD, HARM = 0.002, -0.001


class Exam:
    """Players of whom we know 5 reviews and a few "no"s, and whose latest 30% of reviews must be guessed."""

    def __init__(self, data, split, askable, similar, device, most_players=None):
        reviews, players, games = data
        group = build_group(reviews, players, split, len(games), 0.3, min_reviews=20)
        rng, visible = np.random.default_rng(0), group.visible_thumbs
        n = self.n = min(visible.shape[0], most_players or visible.shape[0])
        pick = np.concatenate([a + rng.choice(b - a, KNOWN, replace=False) for a, b in zip(visible.indptr[:n], visible.indptr[1:n + 1])])
        put = lambda x, kind: torch.as_tensor(np.asarray(x), dtype=kind, device=device)
        self.rows, self.cols, self.disliked = put(np.repeat(np.arange(n), KNOWN), torch.long), put(visible.indices[pick], torch.long), put(visible.data[pick], torch.float32)
        self.hidden = group.hidden[:n].tocsr()
        self.most = most_no(torch.bincount(self.rows, minlength=n))
        mine = group.hidden_player < n
        self.pairs = [x[mine] for x in (group.hidden_player, group.hidden_games, group.hidden_disliked, group.hidden_a_lot)]
        askable_at = put(askable, torch.long)
        # Only what they had reviewed by then. Leaving out the hidden games too would give part of the answer away.
        reviewed = put(group.visible[:n].tocsc()[:, askable].toarray() > 0, torch.bool)
        closeness = closeness_to_shown(self.rows, self.cols, n, put(similar, torch.float32))
        luck = put(rng.random(closeness.shape), torch.float32)
        self.no = {name: askable_at[(closeness if close else luck).masked_fill(reviewed, -torch.inf).topk(count, 1).indices] for name, (count, close) in SITUATIONS.items()}

    def centre(self, learner):
        return learner.centre(self.rows, self.cols, self.disliked, self.n)

    @torch.no_grad()
    def recall(self, learner, centre, no, batch=4000):
        """Recall@20 per player. Known games and "no"s are never suggested, whatever the model does with them."""
        result = []
        for start in range(0, self.n, batch):
            score = learner.play(centre[start:start + batch])
            mine = (self.rows >= start) & (self.rows < start + len(score))
            score[self.rows[mine] - start, self.cols[mine]] = -torch.inf
            score.scatter_(1, no[start:start + batch], -torch.inf)
            truth = torch.as_tensor(self.hidden[start:start + batch].toarray() > 0, device=score.device)
            result.append((truth.gather(1, score.topk(20).indices).sum(1) / truth.sum(1).clamp(max=20)).cpu().numpy())
        return np.concatenate(result)

    @torch.no_grad()
    def step(self, learner, step, no, batch=4000):
        centre = self.centre(learner)
        return torch.cat([learner.moved(step, centre[i:i + batch], no[i:i + batch], torch.ones_like(no[i:i + batch], dtype=torch.bool), self.most[i:i + batch]) for i in range(0, self.n, batch)])

    @torch.no_grad()
    def opinions(self, learner, centre, batch=4000):
        """Thumbs ROC-AUC and hate-play PR-AUC on the hidden reviews, without the player effect (the "no"s cannot change it)."""
        player, game, disliked, a_lot = self.pairs
        down, hate = np.empty(len(player)), np.empty(len(player))
        for start in range(0, self.n, batch):
            _, correction, _, if_disliked = learner.net.decode(centre[start:start + batch])
            mine = (player >= start) & (player < start + len(correction))
            r, c = (torch.as_tensor(x, dtype=torch.long, device=learner.device) for x in (player[mine] - start, game[mine]))
            chance = torch.sigmoid(correction[r, c] + learner.model.game_logit[c])
            down[mine], hate[mine] = chance.cpu().numpy(), (chance * torch.sigmoid(if_disliked[r, c] + learner.model.a_lot_logit[1][c])).cpu().numpy()
        return player_weighted_auc(player, disliked, down), player_weighted_pr_auc(player, disliked * a_lot, hate)


def lead_range(lead, draws=1000):
    rng = np.random.default_rng(0)
    means = [lead[rng.integers(0, len(lead), len(lead))].mean() for _ in range(draws)]
    return float(lead.mean()), *(float(x) for x in np.percentile(means, [2.5, 97.5]))


def verdict(table):
    """table: one row per VAE and situation, with the lead and its 95% range."""
    main = table[table["situation"] == next(iter(SITUATIONS))]
    return {"improvement": bool(main["lead"].mean() > LEAD and (main["low"] > 0).all()), "safe": bool((table["low"] >= HARM).all())}


def setup():
    data = load()
    train = build_group(*data[:2], "train", len(data[2]))
    askable = askable_games(data[2])[0]
    return data, train, askable, similarity_of_games(train.visible)[:, askable]


def learner_for(seed, askable, similar):
    return Learner(torch.load(MODELS / f"hate_vae_{seed}.pt", weights_only=False), askable, similar)


def compare(exam, learner, steps):
    rows = []
    for name, no in exam.no.items():
        base = exam.recall(learner, exam.centre(learner), no)
        for kind, step in steps.items():
            lead, low, high = lead_range(exam.recall(learner, exam.step(learner, step, no), no) - base)
            rows.append({"situation": name, "step": kind, "without": base.mean(), "with": base.mean() + lead, "lead": lead, "low": low, "high": high})
    return rows


def tune():
    data, train, askable, similar = setup()
    learner, main = learner_for(0, askable, similar), next(iter(SITUATIONS))
    exam = Exam(data, "val", askable, similar, learner.device)
    base = exam.recall(learner, exam.centre(learner), exam.no[main]).mean()
    print(f"{exam.n} validation players, VAE alone {base:.4f}", flush=True)
    rows, check = [], lambda step: exam.recall(learner, exam.step(learner, step, exam.no[main]), exam.no[main]).mean()
    for settings in SETTINGS:
        started = time.perf_counter()
        step, history = learner.fit(train.visible_thumbs, **settings, epochs=EPOCHS, check=check)
        rows.append({**settings, "recall": max(history), "lead": max(history) - base, "best_epoch": int(np.argmax(history)), "seconds": time.perf_counter() - started})
        print(rows[-1], [round(float(h), 4) for h in history], flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "learn_no_tuning.csv", index=False)
    best = table.loc[table["recall"].idxmax()]
    settings = {"surprise": bool(best["surprise"]), "lr": float(best["lr"]), "weight_decay": float(best["weight_decay"]), "epochs": int(best["best_epoch"])}
    (OUT / "learn_no_settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    for seed in SEEDS:
        learner = learner_for(seed, askable, similar)
        steps = {kind: learner.fit(train.visible_thumbs, **settings, seed=seed, control=kind == "control")[0] for kind in ("no", "control")}
        torch.save({k: s.state_dict() for k, s in steps.items()}, MODELS / f"no_step_{seed}.pt")
    examine("val", data, askable, similar)


def load_step(learner, seed, kind):
    state = torch.load(MODELS / f"no_step_{seed}.pt", weights_only=True, map_location=learner.device)[kind]
    step = NoStep(learner.typical, learner.net.latent, "surprise" in state).to(learner.device)
    step.load_state_dict(state)
    return step.eval()


def examine(split, data, askable, similar):
    rows, opinions, exam = [], [], None
    for seed in SEEDS:
        learner = learner_for(seed, askable, similar)
        exam = exam or Exam(data, split, askable, similar, learner.device)
        steps = {kind: load_step(learner, seed, kind) for kind in ("no", "control")}
        rows += [{"vae": seed, **r} for r in compare(exam, learner, steps)]
        no = exam.no[next(iter(SITUATIONS))]
        for name, centre in (("without", exam.centre(learner)), ("with", exam.step(learner, steps["no"], no))):
            thumbs, hate = exam.opinions(learner, centre)
            opinions.append({"vae": seed, "no": name, "thumbs_roc_auc": thumbs, "hate_pr_auc": hate})
    rows, opinions = pd.DataFrame(rows), pd.DataFrame(opinions)
    print(f"{exam.n} {split} players")
    print(rows.round(4).to_string(index=False))
    print(opinions.round(4).to_string(index=False))
    print(verdict(rows[rows["step"] == "no"]), flush=True)
    return rows, opinions


def test():
    data, _, askable, similar = setup()
    rows, opinions = examine("test", data, askable, similar)
    rows.to_csv(OUT / "learn_no.csv", index=False)
    opinions.to_csv(OUT / "learn_no_opinions.csv", index=False)
    (OUT / "learn_no_verdict.json").write_text(json.dumps(verdict(rows[rows["step"] == "no"])), encoding="utf-8")


if __name__ == "__main__":
    {"tune": tune, "test": test}[sys.argv[1]]()
