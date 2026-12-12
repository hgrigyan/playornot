"""Pack the trained VAE into small files that the web page can run in a browser.

Run from the project folder:  python -m playornot.export_web   (with src on PYTHONPATH)
It needs checkpoints/hate_vae_0.pt (made by `run_hate_play noise`) and no_step_0.pt (made by `run_learn_no tune`), and writes web/model/ and web/tests/expected.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.isotonic import IsotonicRegression

from playornot.autoencoder import PLAYER_PRIOR
from playornot.data import build_group, load
from playornot.learn_no import NoStep
from playornot.questions import similarity_of_games
from playornot.uncertainty import show_only
from playornot.vae import VAEModel, vae_input

ASKABLE = 300     # the demo only asks about this many best-known games, most famous first
MOST = 40         # pickiness is prepared for up to this many answers
CROWD = 500       # real training players drawn as faint dots (positions only)
ADULT, EXPLICIT = {"Hentai", "NSFW"}, {"Sexual Content", "Nudity"}   # with one tag of each, a game is never suggested


def shrink_to_bytes(weights):
    """Store each row as whole numbers from -127 to 127, plus one scale per row. Four times smaller."""
    scale = np.maximum(np.abs(weights).max(1), 1e-12) / 127
    return np.round(weights / scale[:, None]).astype(np.int8), scale.astype(np.float32)


def correct(promised, happened, points=40):
    """A curve from the promised chance to what really happened, always rising, as `points` corner points."""
    curve = IsotonicRegression(out_of_bounds="clip").fit(promised, happened)
    x = np.unique(np.quantile(promised, 1 - np.geomspace(1, 2e-4, points)))
    return x, curve.predict(x)


def pickiness(thumbs, most=MOST):
    """table[n, d]: the share of players who dislike fewer than d of n random games of theirs (ties count half)."""
    table = np.zeros((most + 1, most + 1))
    reviews = np.diff(thumbs.indptr)
    for n in range(1, most + 1):
        some = show_only(thumbs[np.flatnonzero(reviews >= n)], n)
        share = np.bincount(np.asarray(some.sum(1)).ravel().astype(int), minlength=n + 1)[:n + 1]
        share = share / share.sum()
        table[n, :n + 1] = np.cumsum(share) - share / 2
    return table


def answers_to_outputs(model, games, answers, step=None, no=()):
    """The exact answer of the full model. answers: 1 = disliked, 0 = liked, -1 = played, opinion unknown.

    no: games the player has not played, which move the cloud by the learned step.
    """
    rows = torch.zeros(len(games), dtype=torch.long, device=model.device)
    cols, a = torch.as_tensor(games, device=model.device), torch.as_tensor(answers, device=model.device)
    model.net.eval()
    with torch.no_grad():
        x, *counts = vae_input(rows, cols, (a == 1).float(), a == -1, 1, model.net.n_games)
        mu, logvar = model.net.encode(x)
        if no:
            no = torch.as_tensor([no], device=model.device)
            mu = step(mu, no, torch.ones_like(no, dtype=torch.bool), torch.log_softmax(model.net.decode(mu)[0], 1))
        play, dislike, _, if_disliked = model._decode(mu, *counts)
        return mu[0].cpu().numpy(), torch.exp(0.5 * logvar)[0].cpu().numpy(), play[0].cpu().numpy(), (torch.sigmoid(dislike) * torch.sigmoid(if_disliked))[0].cpu().numpy(), torch.sigmoid(dislike)[0].cpu().numpy()


def askable_games(games, root=Path(".")):
    """The games the page asks about, most famous first, which games it never shows, and how famous every game is."""
    hidden = games["tags"].map(lambda tags: bool(ADULT & set(tags)) and bool(EXPLICIT & set(tags))).to_numpy()
    # Famous on Steam itself. Our own review counts would not do: Counter-Strike has only 3% of its reviews in the data.
    fame = pd.read_csv(root / "data" / "raw" / "games.csv", usecols=["app_id", "user_reviews"]).set_index("app_id")["user_reviews"].reindex(games["app_id"]).to_numpy()
    return np.argsort(np.where(hidden, 1, -fame), kind="stable")[:ASKABLE], hidden, fame


def main(root=Path(".")):
    reviews, players, games = load(root)
    train, val = (build_group(reviews, players, s, len(games)) for s in ("train", "val"))
    model: VAEModel = torch.load(root / "checkpoints" / "hate_vae_0.pt", weights_only=False)
    n = len(games)
    first, middle_in, middle_out, last = (layer for part in (model.net.encoder, model.net.decoder) for layer in part if hasattr(layer, "weight"))
    numpy = lambda t: t.detach().cpu().numpy()

    # The two directions in which real players differ the most, for drawing the cloud.
    centres, _ = model.encode(train.visible_thumbs[:80_000])
    middle = centres.mean(0)
    flat = np.linalg.svd(centres - middle, full_matrices=False)[2][:2]
    crowd = (centres[:: len(centres) // CROWD][:CROWD] - middle) @ flat.T

    counts = np.asarray(train.visible.sum(0)).ravel()
    askable, hidden, fame = askable_games(games, root)
    hate_rate = np.bincount(train.visible.indices, train.visible_thumbs.data * train.visible_a_lot.data, n)
    hate_rate = (hate_rate + 20 * hate_rate.sum() / counts.sum()) / (counts + 20)
    promised = model.score_hate_pairs(val.visible_thumbs, val.hidden_player, val.hidden_games)
    curve = correct(promised, val.hidden_disliked * val.hidden_a_lot)

    learned = torch.load(root / "checkpoints" / "no_step_0.pt", weights_only=True, map_location=model.device)["no"]
    step = NoStep(learned["typical"], model.net.latent, "surprise" in learned).to(model.device)
    step.load_state_dict(learned)

    inputs, inputs_scale = shrink_to_bytes(numpy(first.weight).T[:3 * n])
    outputs = np.concatenate([numpy(last.weight)[:2 * n], numpy(last.weight)[3 * n:]])          # play, dislike, a lot if disliked
    outputs, outputs_scale = shrink_to_bytes(outputs)
    arrays = {
        "inputs": inputs, "inputsScale": inputs_scale, "inputCount": numpy(first.weight)[:, -1], "inputBias": numpy(first.bias),
        "toCloud": numpy(middle_in.weight), "toCloudBias": numpy(middle_in.bias), "fromCloud": numpy(middle_out.weight), "fromCloudBias": numpy(middle_out.bias),
        "outputs": outputs, "outputsScale": outputs_scale, "outputsBias": np.concatenate([numpy(last.bias)[:2 * n], numpy(last.bias)[3 * n:]]),
        "gameLogit": numpy(model.game_logit), "aLotLogit": numpy(model.a_lot_logit[1]), "hateRate": hate_rate,
        "flat": flat, "flatMiddle": middle @ flat.T, "crowd": crowd, "askable": askable.astype(np.int16), "askableFame": fame[askable],
        "similar": np.round(255 * np.sqrt(similarity_of_games(train.visible)[:, askable])).astype(np.uint8),
        "correctX": curve[0], "correctY": curve[1], "pickiness": pickiness(train.visible_thumbs[:80_000]),
        "noStep": numpy(step.direction)[askable], "noTypical": numpy(step.typical)[askable], "noSurprise": numpy(step.surprise),
    }
    out = root / "web" / "model"
    out.mkdir(parents=True, exist_ok=True)
    index, blob = {}, bytearray()
    for name, array in arrays.items():
        array = np.ascontiguousarray(array if array.dtype in (np.int8, np.uint8, np.int16) else array.astype(np.float32))
        blob += b"\0" * (-len(blob) % 4)
        index[name] = {"type": array.dtype.name, "shape": list(array.shape), "start": len(blob)}
        blob += array.tobytes()
    (out / "model.bin").write_bytes(bytes(blob))
    numbers = sum(w.numel() for w in model.net.parameters()) + step.direction[askable].numel() + step.surprise.numel()   # a "no" is only learned for askable games
    about = {"arrays": index, "baseRate": model.base_rate, "playerPrior": PLAYER_PRIOR, "learnedNumbers": numbers, "hidden": np.flatnonzero(hidden).tolist(), "games": games["title"].tolist()}
    (out / "model.json").write_text(json.dumps(about, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")

    # Invented players with the full model's answers, so that the page's own arithmetic can be tested against it.
    find = {t: i for i, t in enumerate(games["title"])}
    cases = [[("Factorio", 0)], [("Factorio", 0), ("RimWorld", 0), ("PUBG: BATTLEGROUNDS", 1)], [("DARK SOULS™ III", 0), ("Terraria", -1), ("Dota 2", 1), ("Undertale", 0), ("Rust", 1)]]
    refused = [[], ["Dota 2", "Stellaris"], [games["title"][g] for g in askable[20:32]]]   # none, a few, and more than the step was trained on
    expected = []
    for case, no in zip(cases, refused):
        no = [find[t] for t in no]
        picked, given = [find[t] for t, _ in case], [a for _, a in case]
        mu, sigma, play, hate, dislike = answers_to_outputs(model, picked, given, step, no)
        expected.append({"games": picked, "answers": given, "no": no, "centre": ((mu - middle) @ flat.T).tolist(), "logWidth": float(np.log(sigma).mean()), "top20": np.argsort(-play)[:20].tolist(),
                         "dislike": dislike[:50].tolist(), "hate": hate[:50].tolist()})
    tests = root / "web" / "tests"
    tests.mkdir(exist_ok=True)
    (tests / "expected.json").write_text(json.dumps(expected), encoding="utf-8")
    print(f"{numbers:,} learned numbers, packed into {len(blob) / 1e6:.1f} MB")
    print("hate-play chance promised -> corrected:", [(round(float(x), 3), round(float(np.interp(x, *curve)), 3)) for x in (0.05, 0.1, 0.2, 0.4, 0.6)])


if __name__ == "__main__":
    main()
