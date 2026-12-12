import numpy as np
import pandas as pd

from playornot.run_learn_no import SITUATIONS, Exam, lead_range, verdict


def table(lead, low):
    return pd.DataFrame([{"situation": s, "lead": lead, "low": low} for s in SITUATIONS for _ in range(3)])


def test_the_rule_needs_a_big_enough_lead_for_an_improvement_and_no_harm_anywhere_to_be_safe():
    assert verdict(table(0.003, 0.001)) == {"improvement": True, "safe": True}
    assert verdict(table(0.0015, 0.001)) == {"improvement": False, "safe": True}
    assert verdict(table(0.003, -0.0005)) == {"improvement": False, "safe": True}
    one_bad = table(0.003, 0.001)
    one_bad.loc[one_bad.index[-1], "low"] = -0.002   # harm in the last situation only
    assert verdict(one_bad) == {"improvement": True, "safe": False}


def test_the_range_surrounds_the_average_lead():
    lead, low, high = lead_range(np.random.default_rng(1).normal(0.01, 0.1, 5000))
    assert low < lead < high and high - low < 0.01


def test_a_no_may_be_a_game_the_player_reviews_later():
    """Otherwise a "no" would tell the model which games are not among the hidden answers."""
    players, games = 40, 40
    reviews = pd.DataFrame({"player": np.repeat(np.arange(players), 30), "game": np.tile(np.arange(30), players), "turn": np.tile(np.arange(30), players), "liked": True, "a_lot": False,
                            "date": np.tile(pd.date_range("2020-01-01", periods=30), players)})
    data = reviews, pd.DataFrame({"split": ["test"] * players}), pd.DataFrame({"title": [str(i) for i in range(games)]})
    exam = Exam(data, "test", np.arange(games), np.ones((games, games)), "cpu")
    hidden = exam.hidden.toarray() > 0
    seen_before = ~hidden & (np.arange(games) < 30)
    no = exam.no["8 close"].numpy()
    rows = np.arange(players)[:, None]
    assert not seen_before[rows, no].any()   # never a game they had already played
    assert hidden[rows, no].any()            # but possibly one they play later
