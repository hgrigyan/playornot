"""Game tags, used to clean the data and colour the taste map. Never used for training."""
import csv

import pandas as pd


def read_second_source(path):
    """Read {app_id: [tags]} from the FronkonGames CSV, skipping games without tags.

    Its header glues "Discount" and "DLC count" into one name, which shifts every later
    column by one. We repair that, then insist that every row lines up.
    """
    tags = {}
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        header = next(rows)
        if "DiscountDLC count" in header:
            i = header.index("DiscountDLC count")
            header[i:i + 1] = ["Discount", "DLC count"]
        id_col, tag_col = header.index("AppID"), header.index("Tags")
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"expected {len(header)} values but got {len(row)} in the row for app {row[id_col]}")
            found = [t.strip() for t in row[tag_col].split(",") if t.strip()]
            if found:
                tags[int(row[id_col])] = found
    return tags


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
