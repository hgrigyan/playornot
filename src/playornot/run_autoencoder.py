"""Tune the plain autoencoder on validation players and score the chosen setting once on test players.

The same rules as the baselines: 10 random settings, the same data, the same scoring code.
Run from the project folder:  python -m playornot.run_autoencoder   (with src on PYTHONPATH)
"""
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from playornot.autoencoder import AutoencoderModel
from playornot.data import build_group, load
from playornot.metrics import evaluate_ranking, player_weighted_auc, player_weighted_pr_auc
from playornot.run_baselines import sample
from playornot.time_features import trend_from

TRIALS = 10
MAX_EPOCHS = 30
PATIENCE = 3
CHECK_PLAYERS = 10_000   # early stopping looks at this many validation players, to save time
PLAY_TOLERANCE = 0.95    # a setting may be at most 5% worse at play than the best one

SPACE = {
    "hidden": ("choice", [300, 600, 1000]),
    "latent": ("choice", [32, 64, 128, 200]),
    "hide": ("uniform", 0.1, 0.7),
    "lr": ("log", 3e-4, 3e-3),
    "like_weight": ("log", 0.1, 30),
    "dropout": ("uniform", 0.0, 0.5),
    "weight_decay": ("log", 1e-6, 1e-2),
}
# Recency weighting (AutoencoderModel's half_life) and the trend boost are both left out of the search:
# tested fairly, neither helped (results/time_features.md). To try them again, add
# "half_life": ("choice", [np.inf, 90.0, 180.0, 365.0, 730.0, 1460.0]) above and more trend settings below.
TREND_WINDOWS = [30]
TREND_STRENGTHS = [0.0]


def pick_best(trials):
    """The setting best at spotting thumbs down, among those whose play score is close to the best."""
    close = trials["recall"] >= PLAY_TOLERANCE * trials["recall"].max()
    return int(trials.loc[close, "auc"].idxmax())


def evaluate(model, group, players=None, trend=None, window=0, strength=0.0):
    """Recall@20 and NDCG@20 (play scores plus the trend boost), and for all players also ROC-AUC and PR-AUC."""
    end = group.visible.shape[0] if players is None else players

    def play_scores(rows, start):
        stop = start + rows.shape[0]
        scores = model.score(group.visible_thumbs[start:stop], group.visible_age[start:stop])
        return scores if trend is None else trend.boost(scores, group.cutoff_day[start:stop], window, strength)

    play = evaluate_ranking(play_scores, group.visible[:end], group.hidden[:end])
    if players is not None:
        return play
    guesses = model.score_pairs(group.visible_thumbs, group.hidden_player, group.hidden_games, group.visible_age)
    truth = (group.hidden_player, group.hidden_disliked, guesses)
    return {**play, "auc": player_weighted_auc(*truth), "pr_auc": player_weighted_pr_auc(*truth)}


def tune(root, name, title, model_class, space, trials, max_epochs, device, fit_inputs=lambda train: {}, describe=lambda model, val: {}):
    """Try `trials` random settings on validation players, pick one with pick_best, score it once on test players.

    fit_inputs(train) gives extra inputs for fit, and describe(model, val) extra numbers to record for each try.
    Writes results/{name}.csv, results/{name}_tuning.csv and results/{name}.md.
    """
    reviews, players, games = load(root)
    train, val, test = (build_group(reviews, players, split, len(games)) for split in ("train", "val", "test"))
    trend = trend_from(reviews, players, len(games))
    rng = np.random.default_rng(zlib.crc32(title.encode() if name == "autoencoder" else name.encode()))
    on_gpu = torch.cuda.is_available() and device != "cpu"

    tries, models = [], []
    for trial in range(trials):
        settings = sample(space, rng)
        if on_gpu:
            torch.cuda.reset_peak_memory_stats()
            already_used = torch.cuda.memory_allocated()   # by the models of earlier tries, which are kept
        started = time.perf_counter()
        model = model_class(**settings, epochs=max_epochs, patience=PATIENCE, device=device)
        model.fit(train.visible_thumbs, check=lambda m: evaluate(m, val, CHECK_PLAYERS)["recall"], ages=train.visible_age, **fit_inputs(train))
        seconds = time.perf_counter() - started
        boosts = [(w, s) for w in TREND_WINDOWS for s in TREND_STRENGTHS]
        window, strength = max(boosts, key=lambda b: evaluate(model, val, CHECK_PLAYERS, trend, *b)["recall"])
        result = evaluate(model, val, None, trend, window, strength)
        tries.append({**settings, "trend_window": window, "trend_strength": strength, **result, **describe(model, val),
                      "epochs": model.best_epoch, "fit_seconds": seconds, "gpu_memory_gb": (torch.cuda.max_memory_allocated() - already_used) / 1e9 if on_gpu else 0.0})
        models.append(model)
        print(f"trial {trial + 1}: recall {result['recall']:.4f}  auc {result['auc']:.4f}  epochs {model.best_epoch}  {seconds:.0f}s  {settings}", flush=True)

    table = pd.DataFrame(tries)
    best = pick_best(table)
    result = evaluate(models[best], test, None, trend, table.loc[best, "trend_window"], table.loc[best, "trend_strength"])
    summary = {"settings": {k: table.loc[best, k] for k in [*space, "trend_window", "trend_strength"]}, "val_recall": table.loc[best, "recall"], "val_auc": table.loc[best, "auc"],
               **{f"test_{k}": v for k, v in result.items()}, **table.loc[best, ["epochs", "fit_seconds", "gpu_memory_gb"]].to_dict()}

    out = root / "results"
    out.mkdir(exist_ok=True)
    table.to_csv(out / f"{name}_tuning.csv", index=False)
    pd.DataFrame([summary]).to_csv(out / f"{name}.csv", index=False)
    write_markdown(summary, trials, out / f"{name}.md", title)
    print(summary)
    return models[best], summary


def main(root=Path("."), trials=TRIALS, max_epochs=MAX_EPOCHS, device=None):
    return tune(root, "autoencoder", "Autoencoder", AutoencoderModel, SPACE, trials, max_epochs, device)


def write_markdown(s, trials, path, title):
    settings = ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in s["settings"].items())
    lines = [
        f"# {title} results", "",
        f"{trials} random settings were tried on validation players, with the same data and scoring code as the baselines.",
        f"The chosen one is the best at spotting thumbs down among the settings whose Recall@20 is within {1 - PLAY_TOLERANCE:.0%} of the best.",
        "It was then scored once on test players. Compare with [baselines.md](baselines.md): EASE 0.165 Recall@20, averages 0.824 ROC-AUC.", "",
        "| Validation Recall@20 | Validation ROC-AUC | Test Recall@20 | Test NDCG@20 | Test ROC-AUC | Test PR-AUC | Epochs | Training time | GPU memory |",
        "|---|---|---|---|---|---|---|---|---|",
        f"| {s['val_recall']:.3f} | {s['val_auc']:.3f} | {s['test_recall']:.3f} | {s['test_ndcg']:.3f} | {s['test_auc']:.3f} | {s['test_pr_auc']:.3f} "
        f"| {s['epochs']:.0f} | {s['fit_seconds']:.0f} s | {s['gpu_memory_gb']:.2f} GB |", "",
        f"Settings: {settings}", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
