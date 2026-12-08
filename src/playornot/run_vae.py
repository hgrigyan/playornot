"""Tune the VAE exactly like the plain autoencoder, and record how its clouds behave.

Run from the project folder:  python -m playornot.run_vae   (with src on PYTHONPATH)
"""
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from playornot.run_autoencoder import MAX_EPOCHS, SPACE, TRIALS, tune
from playornot.vae import VAEModel

VAE_SPACE = {**SPACE, "beta": ("log", 0.1, 2.0)}   # beta: how strongly clouds are pulled towards the bell curve


def describe_clouds(model, val):
    """How many cloud dimensions are used, and whether players with fewer reviews get wider clouds.

    width_vs_reviews is the rank correlation between a player's cloud width (in the used dimensions)
    and their number of visible reviews. It should be clearly negative.
    """
    _, width = model.encode(val.visible_thumbs)
    used = width.mean(0) < 0.9
    typical = width[:, used].mean(1) if used.any() else width.mean(1)
    reviews = np.diff(val.visible_thumbs.indptr)
    varies = np.ptp(typical) > 0 and np.ptp(reviews) > 0   # a correlation needs both to vary
    return {"used_dimensions": int(used.sum()), "width_vs_reviews": float(spearmanr(typical, reviews).statistic) if varies else float("nan")}


def main(root=Path("."), trials=TRIALS, max_epochs=MAX_EPOCHS, device=None):
    return tune(root, "vae", "VAE", VAEModel, VAE_SPACE, trials, max_epochs, device,
                fit_inputs=lambda train: {"a_lot": train.visible_a_lot}, describe=describe_clouds)


if __name__ == "__main__":
    main()
