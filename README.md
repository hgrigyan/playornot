# PlayOrNot

Can a model learn your taste in games from a few questions, and warn you about the games you will sink hours into and still hate?

PlayOrNot trains a variational autoencoder (VAE) on Steam reviews. It places each player in a "taste space", knows how unsure it is about them, and uses that to choose what to ask next. The full plan is in [docs/design.md](docs/design.md).

## Who did what

**All of the code was written by Claude, an AI assistant.** The ideas, decisions and testing below are Hayk Grigoryan's:

- **The topic:** taste in games, learned from Steam reviews with a VAE, with hate-play as the most important part.
- **The question rule:** ask about a game close to the ones you like, and after a "no" jump to something far away that could still suit you.
- **What "played a lot" means:** compared with the typical playtime of that game, not a fixed number of hours.
- **Two of the six answers:** "haven't, but I want to" and "haven't, and I don't want to".
- **Hate-play inside the VAE:** let it learn this itself instead of multiplying two separate guesses.
- **Fair comparisons:** measure luck before deciding what counts as a win, give every method the same tuning and the same players, and compare computing cost.
- **The look of the web page:** the shrinking cloud of dots instead of a progress bar, the contour lines, the heartbeat, the purple and the joke.
- **Testing by playing:** found that it asked about games nobody knows, changed questions too abruptly and suggested unwanted games.
- **What to leave out:** the genre test, hours that would be peeking, and ideas that failed their test.

The full list, including the ideas that did not work: [docs/DECISIONS.md](docs/DECISIONS.md).

## Roadmap

- [x] Explore the data: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb)
- [x] Fill in missing tags, clean and split the data
- [x] Baselines, tuned the same way: [results/baselines.md](results/baselines.md)
- [x] Plain autoencoder: [results/autoencoder.md](results/autoencoder.md)
- [x] VAE, with the like weight and other settings tuned by random search: [results/vae.md](results/vae.md)
- [x] Check that the uncertainty is real, after tuning: [results/uncertainty.md](results/uncertainty.md)
- [x] Question experiment: [results/questions.md](results/questions.md)
- [x] Hate-play: [results/hate_play.md](results/hate_play.md)
- [x] Live demo: a [mind reader](web/) that runs in the browser
- [x] Learning from "I haven't played it" (no real gain, not used): [results/learn_no.md](results/learn_no.md)
- [x] Final notebook, the whole story in one place: [notebooks/02_playornot.ipynb](notebooks/02_playornot.ipynb)

## Play it

**[hgrigyan.github.io/playornot](https://hgrigyan.github.io/playornot/)**

The mind reader is a web page that runs the trained VAE in your browser. To run it yourself, from the project folder:

```bash
python -m http.server 8732 --directory web     # then open http://localhost:8732
node --test web/tests/*.test.mjs               # checks the browser against the full Python model
```

## Get the data

Two public datasets are used. They are too big for this repository, so download them from the project folder:

```bash
mkdir -p data/download data/raw data/raw_tags

# Reviews: https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam (CC0, 692 MB)
curl -L -o data/download/archive.zip "https://www.kaggle.com/api/v1/datasets/download/antonkozyriev/game-recommendations-on-steam"
unzip data/download/archive.zip -d data/raw

# Tags: https://huggingface.co/datasets/FronkonGames/steam-games-dataset (MIT, 401 MB)
curl -L -o data/raw_tags/games.csv "https://huggingface.co/datasets/FronkonGames/steam-games-dataset/resolve/main/games.csv"
```

## Run it

Written with Python 3.14. On Windows, `pip` installs PyTorch without GPU support; for the GPU version, install `torch` first with the command from [pytorch.org](https://pytorch.org/get-started/locally/).

```bash
pip install -r requirements.txt
python -m pytest                                  # run the tests
PYTHONPATH=src python -m playornot.preprocess     # about 2 minutes, writes data/processed
PYTHONPATH=src python -m playornot.run_baselines  # about 1 hour on a CPU, writes results/
PYTHONPATH=src python -m playornot.run_autoencoder  # about 15 minutes on a GPU, writes results/
PYTHONPATH=src python -m playornot.run_vae          # the VAE, needs a GPU
PYTHONPATH=src python -m playornot.run_questions test    # the question experiment (first noise, then tune)
PYTHONPATH=src python -m playornot.run_hate_play tune    # hate-play in three steps: tune,
PYTHONPATH=src python -m playornot.run_hate_play noise   # train the 3 VAEs (the demo uses the first),
PYTHONPATH=src python -m playornot.run_hate_play test    # and compare them with the averages
PYTHONPATH=src python -m playornot.run_learn_no tune     # the learned step for games people haven't played (then test)
PYTHONPATH=src python -m playornot.export_web       # packs the trained VAE for the web page
jupyter lab                                       # the notebooks. The EDA one needs about 10 GB of free memory
```

In PowerShell, run `$env:PYTHONPATH = "src"` first and leave out the `PYTHONPATH=src` part.

## Folders

| Folder | What is in it |
|---|---|
| `src/playornot` | The code |
| `tests` | Tests for the code and the hand-written files |
| `manual` | Hand-checked lists: 12 entries that are not games, and tags for 18 games |
| `web` | The mind reader page, with the trained model packed for the browser |
| `notebooks` | Notebooks with their outputs |
| `results` | Scores of every model |

See [docs/AI_USAGE.md](docs/AI_USAGE.md) for how AI was used, and [docs/DECISIONS.md](docs/DECISIONS.md) for what Hayk decided.
