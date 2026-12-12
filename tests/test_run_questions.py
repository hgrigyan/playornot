import numpy as np

from playornot.questions import Pool, Random, play
from playornot.run_questions import learning_curve, verdict
from test_autoencoder import clustered


def test_curve_shows_the_model_one_more_answer_each_time():
    thumbs, hidden = clustered(), clustered(seed=3)
    hidden.data = np.ones_like(hidden.data)
    pool, heard = Pool(thumbs), []

    def brain(answers):
        heard.append(np.diff(answers.indptr).tolist()[0])
        return np.zeros(answers.shape)

    curve = learning_curve(brain, pool, play(Random(0), pool, 3), hidden, steps=3)
    assert curve.shape == (4, thumbs.shape[0]) and heard == [0, 1, 2, 3]


def test_a_win_needs_every_trained_vae_to_agree_and_a_gap_above_the_noise():
    def gaps(*values):
        return [{"gap": v, "low": v - 0.001, "high": v + 0.001} for v in values]

    assert verdict(gaps(0.006, 0.007, 0.005), margin=0.003) == "win"
    assert verdict(gaps(0.006, 0.007, 0.0005), margin=0.003) == "tie"    # one VAE is not clearly above zero
    assert verdict(gaps(0.0025, 0.0025, 0.0025), margin=0.003) == "tie"  # steady, but no bigger than the noise
