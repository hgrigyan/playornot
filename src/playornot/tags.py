"""Find out what each entry on Steam is, from two kinds of labels.

Genres are set by the store. We use them to remove software.
Tags are written by players. We use them only for the taste map and the genre test, never for
cleaning (they call real games software) and never for training.
"""
import csv

import pandas as pd

SOFTWARE_GENRES = {
    "Accounting", "Animation & Modeling", "Audio Production", "Design & Illustration", "Education", "Game Development",
    "Photo Editing", "Software Training", "Utilities", "Video Production", "Web Publishing",
}


def read_second_source(path):
    """Read the FronkonGames CSV. Returns two dictionaries: {app_id: [tags]} and {app_id: [genres]}.

    Its header glues "Discount" and "DLC count" into one name, which shifts every later
    column by one. We repair that, then insist that every row lines up.
    """
    tags, genres = {}, {}
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        if "DiscountDLC count" in header:
            i = header.index("DiscountDLC count")
            header[i:i + 1] = ["Discount", "DLC count"]
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"line {rows.line_num}: expected {len(header)} values but got {len(row)}")
            entry = dict(zip(header, row))
            for found, column in [(tags, "Tags"), (genres, "Genres")]:
                found[int(entry["AppID"])] = [v.strip() for v in entry[column].split(",") if v.strip()]
    return tags, genres


def official_software(genres):
    """The ids of everything that Steam itself lists under a software genre."""
    return {app_id for app_id, names in genres.items() if SOFTWARE_GENRES & set(names)}


def read_manual_tags(path):
    """Read {app_id: [tags]} from our hand-written file (tags separated by ';')."""
    table = pd.read_csv(path)
    return {app_id: tags.split(";") for app_id, tags in zip(table["app_id"], table["tags"])}


def merge_tags(original, second, manual):
    """Fill empty tag lists from the second source first, then from our own labels."""
    rows = []
    for app_id, own in original.items():
        options = [(own, "kaggle"), (second.get(app_id), "second source"), (manual.get(app_id), "manual")]
        rows.append(next((option for option in options if option[0]), ([], "none")))
    return pd.DataFrame(rows, columns=["tags", "tag_source"], index=original.index)
