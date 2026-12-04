# PlayOrNot: design

## The idea

Train a variational autoencoder (VAE) on Steam reviews. It places each player in a "taste space" as a cloud: the centre is the best guess of their taste, and the width is how unsure the model is.

**Main question:** which way of choosing questions learns a player's taste fastest?

**Second question:** can we predict *hate-play*, meaning games someone plays a lot and still gives a thumbs down?

This is a learning project. Beating simple baselines is a goal, but an honest result is worth more than a good-looking one.

## Data

- [Game Recommendations on Steam](https://www.kaggle.com/datasets/antonkozyriev/game-recommendations-on-steam): 41.2M reviews, up to December 2022.
- [Steam Games Dataset](https://huggingface.co/datasets/FronkonGames/steam-games-dataset): fills in missing tags.

Preparation (`src/playornot/preprocess.py`):

1. Remove software and films, using a hand-checked list (`manual/not_games.csv`), and games with a typical playtime near 0.
2. Keep the 5,000 most reviewed games, then players with at least 10 reviews among them.
3. Split by player: 80% train, 10% validation, 10% test.
4. Mark "played a lot": **at least twice the median playtime of that game, and at least 2 hours** (Steam's refund limit). Medians come from training players only.
5. Merge tags in this order: Kaggle, second source, hand-written (`manual/game_tags.csv`, 18 games).

Result: 617,023 players, 5,000 games, 12.4M reviews. 15.5% are thumbs down and 2.5% are hate-play.

**Tags are never used for training.** They are only for cleaning, colouring the map, and the genre test below.

## Model

```
liked games + disliked games + games with a hidden opinion + number of reviews
    -> encoder -> mu, sigma -> sample z -> decoder
    -> for every game: play it?  like it?  play it a lot?
```

- **Show a random subset of a player's reviews, and score the decoder on that same subset,** adding up the loss over the reviews. Few reviews are weak evidence and should give a wide cloud. Scoring on all reviews would make the model equally confident after 2 and 20 reviews.
- **Some thumbs are hidden at random,** so the model learns what "played, opinion unknown" means. The live demo uses this for "I haven't played it, but I'd like to".
- The KL term is phased in gradually, and we log it for each dimension to catch collapse.

### Tuning

Random search over the **like weight**, the KL weight, the size of z, layer size, learning rate and dropout.

Losses cannot be compared between different like weights, because the weight changes the loss itself. Every trial is therefore judged by the same outside measure:

- **Score:** how well the model predicts a validation player's hidden thumbs after seeing 5 of their reviews (log loss, unweighted).
- **Limit:** play predictions (Recall@20) may be at most 5% worse than with like weight 1.

First many short trials on a sample of players, then the best few on all players. Test players are used once, at the very end.

## Experiments

**1. Prediction.** Show 80% of a test player's reviews and predict the rest. Compare popularity, game + player averages, EASE (a strong linear recommender), a plain autoencoder and the VAE. The bar for thumbs is about 0.825 ROC-AUC, from combining game and player averages in an early check.

**2. Is the uncertainty real?** The cloud should shrink as reviews are added, and confident predictions should be right more often. We repeat this after tuning, because a high like weight can cause overconfidence.

**3. Question strategies.** For test players with at least 20 reviews, hide 30% for scoring and ask up to 10 questions from the rest.

| Strategy | Rule |
|---|---|
| Random | Any game |
| Popular | The most reviewed game not asked yet |
| Popular and divisive | Well known *and* splits opinions, a strong simple method in earlier research |
| Nearest, then jump | See below |
| Disagreement | The game on which samples from the cloud disagree most |

*Nearest, then jump:* start with the most popular game. After a like, ask about the closest game not asked yet. After a dislike, look at the games the model still expects the player to like, and pick the one **farthest from what they disliked**. This is the idea behind [maximal marginal relevance](https://www.cs.cmu.edu/~jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf). How far to jump is one number, tuned on validation players.

**The winner is decided now:** the strategy that best predicts hidden thumbs after 5 questions. The full curve from 0 to 10 is shown too.

**4. Genre test.** After the VAE is trained and before the taste map is drawn: can a small classifier guess a game's tags only from where the VAE placed it? If yes, the model discovered genres without being told about them.

**5. Finale.** A taste map, a blend between two players, and a live question session.

## If the VAE loses

Spend at most one evening improving it, then report the result as it is. The other experiments still stand.

## Known limits

- "Play" means "played and reviewed". A missing review does not mean a game was not played.
- The data leaves out playtimes over 1,000 hours, so the most extreme hate-players are missing.
- Hours include play after the review, so hate-play does not say which came first.
- Popularity here is not popularity on Steam. Counter-Strike has only 3% of its reviews in this data.
- Games were chosen using all players' reviews, including test players. This affects only which games are in the project, not the predictions.
- "I'd like to play it" cannot be tested, as there are no wishlists in the data. It is used only in the live demo.
- Questions can also be chosen with simpler probabilistic models, such as [matrix factorization](https://discovery-pp.ucl.ac.uk/1401363/1/ir0422-zhao_ucl.pdf). A comparison with one is a good extension.
