"""Game tags, used to clean the data and colour the taste map. Never used for training."""
import csv

import pandas as pd


# Steam's own genres for things that are not games. The store sets these, not the players.
SOFTWARE_GENRES = {
    "Accounting", "Animation & Modeling", "Audio Production", "Design & Illustration", "Education", "Game Development",
    "Photo Editing", "Software Training", "Utilities", "Video Production", "Web Publishing",
}


def _read_column(path, name):
    """Read {app_id: [values]} from one comma-separated column of the FronkonGames CSV.

    Its header glues "Discount" and "DLC count" into one name, which shifts every later
    column by one. We repair that, then insist that every row lines up.
    """
    found = {}
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        if "DiscountDLC count" in header:
            i = header.index("DiscountDLC count")
            header[i:i + 1] = ["Discount", "DLC count"]
        id_col, value_col = header.index("AppID"), header.index(name)
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"expected {len(header)} values but got {len(row)} in the row for app {row[id_col]}")
            found[int(row[id_col])] = [v.strip() for v in row[value_col].split(",") if v.strip()]
    return found


def read_second_source(path):
    """Read {app_id: [tags]}, skipping games without tags."""
    return {app_id: tags for app_id, tags in _read_column(path, "Tags").items() if tags}


def official_software(path):
    """Everything that Steam itself lists under a software genre.

    Player tags are too noisy for this: Five Nights at Freddy's 4 is tagged "Animation & Modeling".
    """
    return {app_id for app_id, genres in _read_column(path, "Genres").items() if SOFTWARE_GENRES & set(genres)}


def read_manual_tags(path):
    """Read {app_id: [tags]} from our hand-written file (tags separated by ';')."""
    table = pd.read_csv(path)
    return {int(a): t.split(";") for a, t in zip(table["app_id"], table["tags"])}


def merge_tags(original, second, manual):
    """Fill empty tag lists from the second source first, then from our own labels."""
    tags, source = [], []
    for app_id, own in original.items():
        options = [("kaggle", own), ("second source", second.get(app_id)), ("manual", manual.get(app_id))]
        name, chosen = next(((n, t) for n, t in options if t), ("none", []))
        tags.append(list(chosen))
        source.append(name)
    return pd.DataFrame({"tags": tags, "tag_source": source}, index=original.index)
