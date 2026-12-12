"""Tune every baseline the same way on validation players, then score the best of each on test players once.

Run from the project folder:  python -m playornot.run_baselines   (with src on PYTHONPATH)
"""
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from playornot.baselines import EASE, ImplicitALS, ItemKNN, Popularity, ThumbsMF
from playornot.data import build_group, load
from playornot.metrics import evaluate_ranking, player_weighted_auc, player_weighted_pr_auc

TRIALS = 10
K = 20
USES_GRAM = {"Item-kNN", "EASE"}   # these share one precomputed table, whose cost is added to theirs

# Each setting is (kind, low, high) or ("choice", options). "log" samples evenly on a log scale.
SPACES = {
    "Item-kNN": {"task": "play", "model": ItemKNN, "settings": {"neighbours": ("log_int", 10, 1000), "shrink": ("uniform", 0, 200)}},
    "EASE": {"task": "play", "model": EASE, "settings": {"reg": ("log", 10, 100_000)}},
    "MF (play)": {"task": "play", "model": ImplicitALS, "settings": {
        "factors": ("choice", [16, 32, 64, 128]), "reg": ("log", 0.01, 100), "alpha": ("log", 1, 100), "iterations": ("choice", [5, 10, 15])}},
    "Averages (MF with 0 factors)": {"task": "like", "model": ThumbsMF, "settings": {
        "factors": ("choice", [0]), "reg": ("log", 0.1, 1000), "iterations": ("choice", [5, 10])}},
    "MF (thumbs)": {"task": "like", "model": ThumbsMF, "settings": {
        "factors": ("choice", [8, 16, 32, 64]), "reg": ("log", 0.1, 1000), "iterations": ("choice", [5, 10, 15])}},
}


def sample(settings, rng):
    chosen = {}
    for name, (kind, *options) in settings.items():
        if kind == "choice":
            chosen[name] = options[0][rng.integers(len(options[0]))]
        elif kind == "uniform":
            chosen[name] = float(rng.uniform(*options))
        else:
            value = float(np.exp(rng.uniform(np.log(options[0]), np.log(options[1]))))
            chosen[name] = int(round(value)) if kind == "log_int" else value
    return chosen


def fit(method, settings, train, gram):
    model = SPACES[method]["model"](**settings) if method in SPACES else Popularity()
    task = SPACES[method]["task"] if method in SPACES else "play"
    return model.fit(train.visible_thumbs if task == "like" else train.visible, gram=gram)


def score(method, model, group):
    """Play models: Recall@20 and NDCG@20. Thumbs-down models: ROC-AUC and PR-AUC. The first one picks the best setting."""
    if method in SPACES and SPACES[method]["task"] == "like":
        guesses = model.score_pairs(group.visible_thumbs, group.hidden_player, group.hidden_games)
        truth = (group.hidden_player, group.hidden_disliked, guesses)
        return {"auc": player_weighted_auc(*truth), "pr_auc": player_weighted_pr_auc(*truth)}
    return evaluate_ranking(lambda rows, start: model.score(rows), group.visible, group.hidden, k=K)


def gram_of(train):
    """How often each pair of games was reviewed by the same training player."""
    return (train.visible.T @ train.visible).toarray()


def main(root=Path("."), trials=TRIALS):
    reviews, players, games = load(root)
    train, val, test = (build_group(reviews, players, split, len(games)) for split in ("train", "val", "test"))
    started = time.perf_counter()
    gram = gram_of(train)
    gram_seconds, gram_gb = time.perf_counter() - started, getattr(gram, "nbytes", 0) / 1e9
    rng = np.random.default_rng(0)

    tries, summary = [], []
    for method in ["Popularity", *SPACES]:
        candidates = [{}] if method == "Popularity" else [sample(SPACES[method]["settings"], rng) for _ in range(trials)]
        best = None
        for settings in candidates:
            tracemalloc.start()
            started = time.perf_counter()
            model = fit(method, settings, train, gram)
            seconds, peak = time.perf_counter() - started, tracemalloc.get_traced_memory()[1] / 1e9
            tracemalloc.stop()
            if method in USES_GRAM:
                seconds, peak = seconds + gram_seconds, peak + gram_gb
            metric = next(iter(score(method, model, val).values()))   # recall for play models, auc for thumbs models
            if method != "Popularity":
                tries.append({"method": method, **{f"setting_{k}": v for k, v in settings.items()}, "val": metric, "fit_seconds": seconds})
            print(f"{method:30} {metric:.4f}  {seconds:6.1f}s  {settings}", flush=True)
            if best is None or metric > best["val"]:
                best = {"val": metric, "settings": settings, "model": model, "fit_seconds": seconds, "peak_memory_gb": peak}

        result = score(method, best.pop("model"), test)
        summary.append({"method": method, "task": SPACES.get(method, {}).get("task", "play"), **best,
                        "test": next(iter(result.values())), "test_ndcg": result.get("ndcg"), "test_pr_auc": result.get("pr_auc")})

    out = root / "results"
    out.mkdir(exist_ok=True)
    pd.DataFrame(tries).to_csv(out / "baseline_tuning.csv", index=False)
    table = pd.DataFrame(summary)
    table.to_csv(out / "baselines.csv", index=False)
    weight = 1 / np.bincount(test.hidden_player)[test.hidden_player]   # the same weights as the scores use
    write_markdown(table, trials, out / "baselines.md", np.average(test.hidden_disliked, weights=weight))
    print(table.drop(columns="settings").to_string(index=False))


def write_markdown(table, trials, path, dislike_share):
    lines = [
        "# Baseline results", "",
        f"Each method tried {trials} random settings, chosen on validation players. Popularity has no settings.",
        "The best setting of each was then scored once on test players, with their latest 20% of reviews hidden",
        "(rounded down, so 18% on average: 2 of 10, 3 of 19).",
        "Validation and Test use the first measure: Recall@20 for play, ROC-AUC for spotting thumbs down (guessing scores 0.5).",
        "Times and memory for EASE and Item-kNN include the table of games reviewed together, which they share.",
        f"For PR-AUC, guessing scores the share of thumbs down among the hidden reviews: {dislike_share:.3f}.", "",
        "| Method | Predicts | Validation | Test | Test NDCG@20 | Test PR-AUC | Training time | Peak memory | Best settings |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in table.itertuples():
        predicts = "play (Recall@20)" if row.task == "play" else "thumbs down (ROC-AUC)"
        settings = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.settings.items()) or "none"
        ndcg, pr = ("" if pd.isna(value) else f"{value:.3f}" for value in (row.test_ndcg, row.test_pr_auc))
        lines.append(f"| {row.method} | {predicts} | {row.val:.3f} | {row.test:.3f} | {ndcg} | {pr} | {row.fit_seconds:.1f} s | {row.peak_memory_gb:.2f} GB | {settings} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
