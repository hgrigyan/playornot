import types

import numpy as np
import pandas as pd
import pytest

import playornot.run_baselines as runner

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
    # Games 0-9 are disliked by almost everyone, so a working thumbs model must score well above 0.5.
    rows = [(p, g, t, bool(rng.random() < (0.1 if g < 10 else 0.95))) for p in range(n_players) for t, g in enumerate(rng.choice(n_games, 12, replace=False))]
    reviews = pd.DataFrame(rows, columns=["player", "game", "turn", "liked"]).assign(a_lot=lambda d: d["turn"] % 3 == 0, date=lambda d: pd.Timestamp("2020-01-01") + pd.to_timedelta(d["turn"] * 7, unit="D"))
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
    assert (summary.loc[thumbs, "test"] > 0.7).all()


def test_the_best_validation_setting_wins_and_is_scored_on_test_players(tmp_path, monkeypatch):
    groups = {split: types.SimpleNamespace(name=split, visible=None, hidden_player=np.array([0, 1]), hidden_disliked=np.array([0, 1]))
              for split in ("train", "val", "test")}
    monkeypatch.setattr(runner, "load", lambda root: (None, None, list(range(3))))
    monkeypatch.setattr(runner, "build_group", lambda reviews, players, split, n: groups[split])
    monkeypatch.setattr(runner, "gram_of", lambda train: None)
    monkeypatch.setattr(runner, "fit", lambda method, settings, train, gram: settings)
    # The model is just its settings. On validation the score is a made-up number, on test it is 0.5 above it.
    fake = lambda settings: sum(hash(str(v)) % 97 for v in settings.values()) / 100
    monkeypatch.setattr(runner, "score", lambda method, settings, group: {"main": fake(settings) + (0.5 if group.name == "test" else 0)})

    runner.main(tmp_path, trials=5)

    tries = pd.read_csv(tmp_path / "results" / "baseline_tuning.csv")
    summary = pd.read_csv(tmp_path / "results" / "baselines.csv").set_index("method")
    for method, scores in tries.groupby("method")["val"]:
        assert summary.loc[method, "val"] == scores.max()
        assert summary.loc[method, "test"] == pytest.approx(scores.max() + 0.5)
    assert (tmp_path / "results" / "baselines.md").exists()
