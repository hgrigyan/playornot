import numpy as np
import pandas as pd

from playornot.run_baselines import SPACES, main, sample


def test_random_settings_stay_in_range_and_repeat_with_the_same_seed():
    for space in SPACES.values():
        a, b = sample(space["settings"], np.random.default_rng(3)), sample(space["settings"], np.random.default_rng(3))
        assert a == b
        for name, (kind, *options) in space["settings"].items():
            if kind == "choice":
                assert a[name] in options[0]
            else:
                assert options[0] <= a[name] <= options[1]


def test_every_method_gets_the_same_number_of_tries_and_a_test_score(tmp_path):
    rng = np.random.default_rng(0)
    n_players, n_games = 300, 30
    rows = [(p, g, t, bool(rng.random() < 0.8)) for p in range(n_players) for t, g in enumerate(rng.choice(n_games, 12, replace=False))]
    reviews = pd.DataFrame(rows, columns=["player", "game", "turn", "liked"])
    players = pd.DataFrame({"user_id": range(n_players), "split": rng.choice(["train", "val", "test"], n_players, p=[0.6, 0.2, 0.2])})
    folder = tmp_path / "data" / "processed"
    folder.mkdir(parents=True)
    reviews.to_parquet(folder / "reviews.parquet")
    players.to_parquet(folder / "players.parquet")
    pd.DataFrame({"app_id": range(n_games)}).to_parquet(folder / "games.parquet")

    main(tmp_path, trials=2)

    tries = pd.read_csv(tmp_path / "results" / "baseline_tuning.csv")
    assert tries.groupby("method").size().to_dict() == {name: 2 for name in SPACES}
    summary = pd.read_csv(tmp_path / "results" / "baselines.csv").set_index("method")
    assert set(summary.index) == set(SPACES) | {"Popularity"}
    assert summary["test"].between(0, 1).all() and summary["fit_seconds"].ge(0).all()
    thumbs = summary["task"] == "like"
    assert summary.loc[thumbs, "test_pr_auc"].between(0, 1).all() and summary.loc[~thumbs, "test_pr_auc"].isna().all()
    assert (tmp_path / "results" / "baselines.md").exists()
