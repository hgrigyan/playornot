import numpy as np
import pandas as pd

from playornot.run_autoencoder import pick_best


def test_best_spots_dislikes_among_settings_close_to_the_best_play_score():
    trials = pd.DataFrame({"recall": [0.200, 0.195, 0.150, 0.191], "auc": [0.70, 0.80, 0.99, 0.85]})
    # 0.15 is more than 5% below the best recall, so its 0.99 AUC does not count. 0.191 is within 5%.
    assert pick_best(trials) == 3


def test_a_full_run_on_tiny_data_tries_every_setting_and_scores_the_winner_on_test(tmp_path):
    from playornot.run_autoencoder import main
    rng = np.random.default_rng(0)
    n_players, n_games = 300, 30
    rows = [(p, g, t, bool(rng.random() < (0.1 if g < 10 else 0.95))) for p in range(n_players) for t, g in enumerate(rng.choice(n_games, 12, replace=False))]
    folder = tmp_path / "data" / "processed"
    folder.mkdir(parents=True)
    pd.DataFrame(rows, columns=["player", "game", "turn", "liked"]).assign(a_lot=lambda d: d["turn"] % 3 == 0, date=lambda d: pd.Timestamp("2020-01-01") + pd.to_timedelta(d["turn"] * 7, unit="D")).to_parquet(folder / "reviews.parquet")
    pd.DataFrame({"user_id": range(n_players), "split": rng.choice(["train", "val", "test"], n_players, p=[0.6, 0.2, 0.2])}).to_parquet(folder / "players.parquet")
    pd.DataFrame({"app_id": range(n_games)}).to_parquet(folder / "games.parquet")

    main(tmp_path, trials=3, max_epochs=3, device="cpu")

    tries = pd.read_csv(tmp_path / "results" / "autoencoder_tuning.csv")
    summary = pd.read_csv(tmp_path / "results" / "autoencoder.csv").iloc[0]
    assert len(tries) == 3
    assert {"trend_window", "trend_strength"} <= set(tries.columns)
    assert summary["val_recall"] == tries.loc[pick_best(tries), "recall"]
    assert summary["test_auc"] > 0.7 and 0 <= summary["test_recall"] <= 1
    assert (tmp_path / "results" / "autoencoder.md").exists()
