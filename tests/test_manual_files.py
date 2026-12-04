"""The hand-written files are easy to break with a typo, so we check them too."""
from pathlib import Path

import pandas as pd

from playornot.tags import read_manual_tags

MANUAL = Path(__file__).parents[1] / "manual"


def test_excluded_games_are_listed_once_with_a_known_reason():
    table = pd.read_csv(MANUAL / "not_games.csv")
    assert table["app_id"].is_unique
    assert set(table["reason"]) == {"software", "film"}


def test_manual_tags_are_complete_and_not_for_excluded_games():
    assert pd.read_csv(MANUAL / "game_tags.csv")["app_id"].is_unique
    tags = read_manual_tags(MANUAL / "game_tags.csv")
    assert all(tag == tag.strip() and tag for found in tags.values() for tag in found)
    assert not set(tags) & set(pd.read_csv(MANUAL / "not_games.csv")["app_id"])
