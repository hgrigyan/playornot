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

1. Split the players: 80% train, 10% validation, 10% test. This comes first, so that every choice below uses training players only.
2. Remove what is not a game: everything Steam itself lists under a software genre, plus a short hand-checked list (`manual/not_games.csv`). Player tags are too noisy for this. Filtering on software-like tags would also remove 64 real games, such as *Five Nights at Freddy's 4*. Games with a typical playtime near 0 are removed too.
3. Keep the 5,000 most reviewed games, then players with at least 10 reviews among them.
4. Mark "played a lot": **at least twice the median playtime of that game, in its top 25%, and at least 2 hours** (Steam's refund limit).
   - Twice the median alone is too easy for online games: 39% of VRChat players reach it.
   - The top 25% alone is too easy for story games: 7 hours of *To the Moon*, which takes about 5.
5. Number each player's reviews from oldest to newest. Reviews from the same day get a random order.
6. Merge tags in this order: Kaggle, second source, hand-written (`manual/game_tags.csv`, 18 games).

Result: 617,001 players, 5,000 games, 12.4M reviews. 15.6% are thumbs down and 2.0% are hate-play.

### What is hidden from the model when we test it

The players in the test group are strangers to the model. For each of them we show the older reviews and **hide the latest 20%**.

We first planned to hide a random 20%. That lets the model see the future: for 93% of the hidden reviews, it would also see something the same player reviewed later. With a simple "similar games" recommender, random hiding finds 20.8% of the hidden games (Recall@20) and hiding the latest finds only 13.0%. We report both, so the difference is visible.

| | Hide the latest (main result) | Hide at random (shown next to it) |
|---|---|---|
| Question it answers | What will this player do next? | Can we fill the gaps in what we know? |
| Good | Matches real use, no peeking at the future | Covers all periods, and is less affected by new releases and changing taste |
| Bad | Harder: 35% of the hidden reviews are about games that were not out yet when the visible ones ended | Too optimistic |

*Training* still hides reviews at random, because the model has to practise on many different incomplete pictures of a player.

**Tags are never used for training.** They are only for colouring the map and the genre test below, so their order does not affect the model. For the map, each game gets its first tag that is a real genre (387 games start with "Free to Play", which says nothing about taste).

## Model

```
liked games + disliked games + games with a hidden opinion + number of reviews
    -> encoder -> mu, sigma -> sample z -> decoder
    -> for every game: play it?  like it?  play it a lot?
```

- **Show a random subset of a player's reviews, and score the decoder on that same subset,** adding up the loss over the reviews. Few reviews are weak evidence and should give a wide cloud. Scoring on all reviews would make the model equally confident after 2 and 20 reviews.
- **Some thumbs are hidden at random,** so the model learns what "played, opinion unknown" means. The live demo uses this for "I haven't played it, but I'd like to".
- The KL term is phased in gradually, and we log it for each dimension to catch collapse.

### Time features

Allowed only if they would be known at the moment of prediction: from the player's older reviews, or from training players before that player's cut-off date (the day of their last visible review).

- **Recency weighting:** each visible review's input weight halves every *H* days before the cut-off, because taste may drift.
  - *What we found:* with the winning autoencoder settings fixed, no half-life beat "no weighting" by more than chance, and half-lives of a year or less made play predictions worse (`results/time_features.md`). It stays in the code but is left out of the searches.
- **Trend boost:** play scores get `strength × log(1 + training players' reviews of that game in the window before the cut-off)`. The window and strength are tuned on validation, including strength 0. It never touches thumbs.
  - *What we found:* on EASE it never helped, and on its own it scores 0.056 Recall@20, the same as plain popularity (0.057). Games released after a cut-off have no earlier reviews, so the trend cannot see them, and must not. So **EASE + trend is not added to the baselines.**
- **Left out on purpose:** hours as an input and games owned. Both were counted when the data was collected (end of 2022), so they include play and purchases after a player's cut-off, which is information from the future. Price and discount were collected in 2023 and say nothing about liking. Tags stay out, for the genre test.

### Tuning

Random search over the **like weight**, the KL weight, the size of z, layer size, how many reviews are hidden in training, and the learning rate. Each neural model gets 10 random settings, like each baseline.

Losses cannot be compared between different like weights, because the weight changes the loss itself. Every setting is therefore judged on validation players by the shared scoring code. The rule is the same for the plain autoencoder and the VAE:

- Keep the settings whose Recall@20 is within 5% of the best one found.
- Among those, choose the best at spotting thumbs down (ROC-AUC).

Training stops early when Recall@20 on 10,000 validation players stops improving for 3 passes. Test players are used once, at the very end.

### What each part of the VAE is scored on

- **Play:** only the reviews it is shown, added up, which keeps the clouds honest.
- **Thumbs down:** all of the player's reviews, hidden ones included. Scored only on shown reviews, the VAE learned to copy the thumbs in its input: across 10 tries, a higher like weight meant a worse thumbs score on new games (correlation −0.92), and the best was 0.804 ROC-AUC, below the plain averages. With the same 10 settings scored on all reviews, every try reached 0.815–0.825, and cloud width still tracked review count (−0.95 for the winner, unchanged). Only the two tries with an extreme like weight (12 and 23) lost some of it (about −0.78).
- **Played a lot:** all reviews, with two answers per game (if liked, if disliked), each starting from the game's average. At first it was one answer, scored on shown reviews only. Retrained with the same 10 settings, play, thumbs and clouds did not change.

### What counts as success for the VAE

The VAE is scored only on the reviews it is shown, which keeps its uncertainty honest. The plain autoencoder learns to predict hidden reviews directly. **So the VAE may predict a little worse, in exchange for knowing how unsure it is.**

- Its Recall@20 may be at most 10% below the plain autoencoder's, **if** the uncertainty check (experiment 2) passes.
- We try the backup version (neural process) only if the uncertainty check fails, because then the VAE has no advantage left.

## Experiments

**1. Prediction.** Show the oldest 80% of a test player's reviews and predict the latest 20%. The count is rounded down (2 of 10, 3 of 19), so 18% of reviews are hidden on average.

| Method | Predicts | What it is |
|---|---|---|
| Popularity | play | The most reviewed games for everyone. A sanity check only, not tuned |
| Item-kNN | play | Games that share players with the ones you reviewed |
| EASE | play | A linear autoencoder without a middle layer (Steck, 2019) |
| MF (play) | play | Matrix factorization for implicit data (Hu, Koren and Volinsky, 2008) |
| Averages | thumbs | Game effect + player effect. This is matrix factorization with 0 factors |
| MF (thumbs) | thumbs | Matrix factorization on thumbs up and down |
| Plain autoencoder, VAE | both | Our models |

- **Fair tuning:** every method gets the same 10 random settings tried on validation players. The best one is scored once on test players. We also report training time and memory.
- **Play** is scored with Recall@20 and NDCG@20, averaged per player.
- **Thumbs** are scored with ROC-AUC, where each review is weighted by 1 / (that player's number of hidden reviews), so every player counts the same. A per-player AUC is not possible, because most players have only 2 to 5 hidden reviews.
- The scoring code is shared by all models (`src/playornot/metrics.py`), and the results are in `results/baselines.md`.

This is a project about an idea, not a study of recommenders, so the baselines are measuring sticks and nothing more.

**2. Is the uncertainty real?** The cloud should shrink as reviews are added, and confident predictions should be right more often. We repeat this after tuning, because a high like weight can cause overconfidence.

*Result* (`results/uncertainty.md`): clouds shrink and predictions improve with every extra review. But between players with equally many reviews, a narrower cloud does not mean better play predictions, so that check failed. The model's confidence in its own top 20 does track real hits. Clouds are about a quarter too narrow.

**3. Question strategies.** For test players with at least 20 reviews, hide the latest 30% for scoring and ask up to 10 questions about the older ones.

| Strategy | Asks about |
|---|---|
| Random | Any game (5 different random orders, averaged) |
| Popular | The most reviewed game not asked yet |
| Popular and divisive | Well known *and* splits opinions |
| Nearest, then jump | See below. "Close" means that many of the same players reviewed both games, so this rule needs no neural network to choose |
| VAE's choice | The question expected to shrink the player's cloud the most: imagine a liked and a disliked answer, and weigh them by how likely each is |

- We only ask about games the player really reviewed, so every question has a true answer. Asking about any well-known game, where "no review" counts as "never played", is a possible side test. It would be too pessimistic: the 10 most popular games get 0.8 yeses on average.
- EASE is shown as a reference, answering after random and popular questions.

*Nearest, then jump:* start with the most popular game. After a like, ask about the closest game not asked yet. After a dislike, jump: take the games the model still expects the player to like, and pick the one with the highest

```
score = λ · (how well it fits what they liked) − (1 − λ) · (similarity to the closest game they disliked)
```

This is adapted from [maximal marginal relevance](https://www.cs.cmu.edu/~jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf) (Carbonell and Goldstein, 1998), which was made for search results and text summaries.

- λ near 1 stays close to what they liked. A small λ jumps far away from what they disliked.
- The original subtracts similarity to *everything already shown*. We subtract similarity to *disliked* games only, because after a like we want to stay close.
- The authors advise starting with a small λ (0.3) to look around, then a larger one (0.7) to focus. We try that as well as fixed values, and choose on validation players.
- Their evidence is limited: a pilot with five students, and text instead of games. We treat it as an idea to test, not as proof.

**The winner is decided now: the strategy whose model best guesses which hidden games the player reviewed (Recall@20) after 5 questions.** The full curve from 0 to 10 questions is shown too.

**When a lead counts as a win.** All strategies are judged on the same players and the same hidden games. Luck was measured first, on validation players (`results/questions_noise.json`): other random questions move the score by up to 0.001, other players by 0.0016, and another trained VAE by 0.002. A strategy wins against another only if

1. its average lead is more than **0.002**, and
2. with each of 3 separately trained VAEs, the 95% range of the lead is above zero.

Otherwise it is a tie. This rule was committed before any strategy was compared.

*Result* (`results/questions.md`): random questions won against every other strategy. The VAE's choice made the smallest clouds, but was surer without being more right, because unusual questions give a distorted picture of the player.

- *Why play and not thumbs:* the experiment asks how fast a model learns someone's *taste*, and taste decides what people play. The baselines showed that taste barely helps with thumbs (matrix factorization 0.812 vs plain averages 0.824 ROC-AUC), so every strategy might score the same there.
- Thumbs (ROC-AUC and PR-AUC) are always reported as a second score, next to the baselines.
- If a strategy or the VAE turns out clearly better at thumbs, we report it as a separate finding. The main score does not change after we see results.

**4. Hate-play.** For each hidden review of a test player, guess whether it is hate-play (thumbs down, and played a lot).

- *How the VAE does it:* chance of a dislike × chance of playing it a lot **if disliked**. Both come from the VAE, and the second is learned from disliked games only, so nothing assumes that the two are unrelated.
- *Rivals:* each game's own hate-play rate, and the averages (how disliked is the game, how critical is the player, how many of the game's haters played it a lot). Each gets 10 tuning tries on validation players.
- *Hours of the player's older games are not used by any model,* because they include play after the cut-off. The averages with those hours are shown only as "what you would get by peeking".
- *Main score:* PR-AUC, because only about 2% of reviews are hate-play.
- *Is it personal?* Of two people who played the same game, one a hate-player: how often does that one get the higher chance? Knowing only the game scores exactly 0.5.
- **When a lead counts as a win:** it must hold with each of 3 trained VAEs (95% range above zero) and be more than **0.0035** for PR-AUC, or **0.006** for "is it personal?". These are the largest effects of luck measured on validation players (`results/hate_play_noise.json`). The rule was committed before the test run.

*Result* (`results/hate_play.md`): the VAE beat the averages on both measures, PR-AUC 0.122 vs 0.112 and "is it personal?" 0.707 vs 0.662. Its strongest warnings promise about twice too much.

**5. Finale: the mind reader.** A web page (`web/`) that runs the VAE in the visitor's browser, with no server.

- *Start:* the visitor types one game they have played. Then it asks about the 300 most famous games, one at a time, by their number of reviews on Steam itself.
- *Six answers:* liked it, didn't like it, played it with no opinion, haven't but want to, haven't and don't want to, never played it. "Want to" is treated like "played, opinion unknown", which is an assumption: the data has no wishlists. "Never" and "don't want to" move the cloud by a learned step (experiment 6).
- *"I don't want to" is not a dislike.* It is an opinion about a game the visitor has not played, and Steam has no such data. As a stand-in we used famous games close to a player's taste that they never reviewed: 8,000 validation players, 5 known games, 3 such games, 3 trained VAEs. Only never suggesting them gave Recall@20 0.090. Counting them as dislikes gave 0.083. Moving the cloud away from players who would play them gave 0.090 at best (no real difference) and less when stronger. So the page never suggests the game, asks next about something close to the liked games, and shows how many similar players who tried it liked it. It counts as an answer, but the results also need 3 games really played.
- *Which question next:* Hayk's nearest-then-jump rule. In a simulated chat where "never played" is a possible answer, it did as well as any other strategy, and random questions did worst.
- *Only games people know:* after trying it, Hayk had never heard of most games it asked about. Now it starts with the 100 or so most famous games, goes 20 further down the list with every real answer, and 30 back up with every "never played it". On 12,000 validation players and 15 questions, the typical game asked about went from 185,000 to 563,000 reviews on Steam, and games with under 60,000 reviews went from 15% to none. The price: play Recall@20 fell from 0.074 to 0.070. The simulation cannot show whether visitors recognise more games, because it only knows who wrote a review.
- *The cloud:* 100 dots, each a possible version of the visitor drawn from their real cloud, flattened to the two directions in which players differ most (14% of all differences). Blob and contour lines both come from the density of the dots. Its heartbeat is faster (92 beats a minute) while the VAE is unsure and calms down as the cloud shrinks.
- *The page is the architecture,* top to bottom: 15,001 → 300 → 128 → 300 → 20,000, and 10,674,758 learned numbers (10,636,356 in the VAE, 38,402 in the learned step).
- *Results after 8 real answers* (or on request from 3): five games to play and like, with how many of the 100 versions agree; the want-to list, sorted; one hate-play warning with "was I right?"; and how hard the visitor is to please.
- *Honest numbers:* the hate-play chance is corrected on validation players first, because the strongest warnings promise about twice too much.

**6. Can the VAE learn from "I haven't played it"?** The page gets many of these answers, and at first they taught the VAE nothing.

- *Not tried: a plain retrain with an extra input.* Play is scored only on the reviews the VAE is shown, which keeps the cloud honest. Nothing in that score would reward listening to a "no", so it would learn to ignore it.
- *Not tried again: moving the cloud by a hand-made rule.* It never reliably helped (see above).
- *What we train:* the VAE stays frozen, and a small extra part learns which way each "no" should move the cloud. It is scored on the player's games that were **not** shown. Without a "no" it does nothing, so all earlier results stay exactly the same.
  - *Plain step:* every game has its own learned direction, and the steps are added up.
  - *Surprise step:* the same, but a "no" counts more if the VAE expected this player to play that game.
- *Stand-in for a "no":* one of the 300 games the page asks about that the player never reviewed, half of the time close to the games shown, half of the time random. Real refusals are not in the data.
- *Main score:* Recall@20 with 5 known games and 3 "no"s close to them, against only never suggesting those 3 games. Also checked: 1 and 8 close "no"s, and 3 random ones.
- **Rule, written before training:** it is an *improvement* if the average lead is above **0.002** and the 95% range is above zero with each of the 3 VAEs (the rule of the question experiment). It is *safe* if no 95% range reaches below **-0.001**, in all four situations and with each VAE. The page uses it only if it is safe. Settings are chosen on validation players, and test players are used once.
- *Result* (`results/learn_no.md`): **safe, but too small to be an improvement** (average lead 0.0012). The surprise step won on validation players. The page uses it for both "never played it" and "I don't want to", and more than 8 "no"s push no harder than 8.

**Dropped:** the genre test. It would not improve anything, and its result was predictable.

## If the VAE loses

Spend at most one evening improving it, then report the result as it is. The other experiments still stand.

## The final notebook

The assignment asks for one notebook with all outputs already shown. Full tuning takes hours, so the notebook:

- **retrains only the winning setting** of each model (a few minutes in total) and scores it on test players;
- **loads the tuning tables** from `results/`, so the reader can see how each winner was chosen;
- shows the key model code, so it makes sense without opening the other files.

The command that reran each tuning is named next to its table.

## Schedule

The course deadline has passed, and the project continues without one. Left to do: the live demo, then the final notebook.

## Known limits

- "Play" means "played and reviewed". A missing review does not mean a game was not played.
- The data leaves out playtimes over 1,000 hours, so the most extreme hate-players are missing.
- Hours include play after the review, so hate-play does not say which came first.
- Popularity here is not popularity on Steam. Counter-Strike has only 3% of its reviews in this data.
- Only players with 10 or more reviews are used, about 4% of all reviewers. The results describe enthusiasts, not everyone on Steam.
- "I'd like to play it" cannot be tested, as there are no wishlists in the data. It is used only in the live demo.
- Questions can also be chosen with simpler probabilistic models, such as [matrix factorization](https://discovery-pp.ucl.ac.uk/1401363/1/ir0422-zhao_ucl.pdf). A comparison with one is a good extension.
