import csv

import pandas as pd
import pytest

from playornot.tags import merge_tags, official_software, read_manual_tags, read_second_source

# The real file has this broken header: "Discount" and "DLC count" are glued together,
# so every row has one more value than the header has names.
BROKEN_HEADER = ["AppID", "Name", "DiscountDLC count", "Genres", "Tags"]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(rows)
    return path


def test_second_source_reads_tags_despite_the_broken_header(tmp_path):
    path = write_csv(tmp_path / "games.csv", [
        BROKEN_HEADER,
        ["730", "Counter-Strike", "0", "1", "Action,Free To Play", "FPS,Shooter"],
        ["570", "Dota 2", "0", "0", "Strategy", ""],
    ])
    tags, genres = read_second_source(path)
    assert tags == {730: ["FPS", "Shooter"], 570: []}
    assert genres == {730: ["Action", "Free To Play"], 570: ["Strategy"]}


def test_second_source_refuses_rows_that_do_not_line_up(tmp_path):
    path = write_csv(tmp_path / "games.csv", [BROKEN_HEADER, ["730", "Counter-Strike", "0", "Action", "FPS"]])
    with pytest.raises(ValueError, match="expected 6 values"):
        read_second_source(path)


def test_second_source_explains_a_blank_line(tmp_path):
    path = write_csv(tmp_path / "games.csv", [BROKEN_HEADER, ["730", "Counter-Strike", "0", "1", "Action", "FPS"], []])
    with pytest.raises(ValueError, match="line 3: expected 6 values but got 0"):
        read_second_source(path)


def test_official_software_uses_steams_genres_and_not_player_tags(tmp_path):
    path = write_csv(tmp_path / "games.csv", [
        BROKEN_HEADER,
        ["365670", "Blender", "0", "0", "Animation & Modeling,Video Production", "Software"],
        ["388090", "Five Nights at Freddy's 4", "0", "0", "Action,Indie", "Horror,Animation & Modeling"],
    ])
    _, genres = read_second_source(path)
    assert official_software(genres) == {365670}


def test_manual_tags_are_split_into_lists(tmp_path):
    path = write_csv(tmp_path / "manual.csv", [["app_id", "title", "tags"], ["1293830", "Forza Horizon 4", "Racing;Open World"]])
    assert read_manual_tags(path) == {1293830: ["Racing", "Open World"]}


def test_merge_keeps_original_tags_then_second_source_then_manual():
    original = pd.Series({1: ["A"], 2: [], 3: [], 4: []})
    merged = merge_tags(original, second={1: ["B"], 2: ["B"]}, manual={2: ["C"], 3: ["C"]})
    assert merged["tags"].to_dict() == {1: ["A"], 2: ["B"], 3: ["C"], 4: []}
    assert merged["tag_source"].to_dict() == {1: "kaggle", 2: "second source", 3: "manual", 4: "none"}
