import numpy as np
import pandas as pd

from playornot.run_autoencoder import pick_best


def test_a_full_vae_run_records_the_clouds_and_scores_the_winner_on_test(tmp_path):
    from playornot.run_vae import main
    rng = np.random.default_rng(0)
    n_players, n_games = 300, 30
    rows = [(p, g, t, bool(rng.random() < (0.1 if g < 10 else 0.95))) for p in range(n_players) for t, g in enumerate(rng.choice(n_games, 12, replace=False))]
    folder = tmp_path / "data" / "processed"
    folder.mkdir(parents=True)
    reviews = pd.DataFrame(rows, columns=["player", "game", "turn", "liked"])
    reviews["date"] = pd.Timestamp("2020-01-01") + pd.to_timedelta(reviews["turn"] * 7, unit="D")
    reviews["a_lot"] = reviews["turn"] % 3 == 0
    reviews.to_parquet(folder / "reviews.parquet")
    pd.DataFrame({"user_id": range(n_players), "split": rng.choice(["train", "val", "test"], n_players, p=[0.6, 0.2, 0.2])}).to_parquet(folder / "players.parquet")
    pd.DataFrame({"app_id": range(n_games)}).to_parquet(folder / "games.parquet")

    main(tmp_path, trials=3, max_epochs=3, device="cpu")

    tries = pd.read_csv(tmp_path / "results" / "vae_tuning.csv")
    summary = pd.read_csv(tmp_path / "results" / "vae.csv").iloc[0]
    assert len(tries) == 3 and {"beta", "used_dimensions", "width_vs_reviews"} <= set(tries.columns)
    assert summary["val_recall"] == tries.loc[pick_best(tries), "recall"]
    assert summary["test_auc"] > 0.7
    assert (tmp_path / "results" / "vae.md").exists()
