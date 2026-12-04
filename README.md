# PlayOrNot

Can a model learn your taste in games from a few questions, and warn you about the games you will sink hours into and still hate?

PlayOrNot trains a variational autoencoder (VAE) on Steam reviews. It places each player in a "taste space", knows how unsure it is about them, and uses that to choose what to ask next.

## Status

- [x] Explore the data: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb)
- [ ] Clean and split the data
- [ ] Simple baselines
- [ ] VAE
- [ ] Question experiment
- [ ] Live demo

## Get the data

The data is [Game Recommendations on Steam](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam) (CC0). It is a 692 MB download and 2.2 GB unpacked, so it is not in this repository. From the project folder:

```bash
mkdir -p data/download data/raw
curl -L -o data/download/archive.zip "https://www.kaggle.com/api/v1/datasets/download/antonkozyriev/game-recommendations-on-steam"
unzip data/download/archive.zip -d data/raw
```

## Run it

Written with Python 3.14. The EDA notebook needs about 10 GB of free memory and takes around 3 minutes.

```bash
pip install -r requirements.txt
jupyter lab
```

See [docs/AI_USAGE.md](docs/AI_USAGE.md) for how AI was used in this project.
