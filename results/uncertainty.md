# Is the VAE's uncertainty real?

Checked on 61,872 validation players, whom the model never trained on. The three checks were fixed before
looking at any result. Checks 1 and 2 decide, check 3 is a diagnosis. Made with `python -m playornot.uncertainty`.

## 1. Same players, more reviews shown: passed

| Reviews shown | Cloud width | Recall@20 |
|---|---|---|
| 1 | 0.87 | 0.089 |
| 2 | 0.78 | 0.101 |
| 3 | 0.72 | 0.110 |
| 5 | 0.65 | 0.124 |
| 8 | 0.57 | 0.139 |
| all | 0.50 | 0.151 |

Every extra review makes the cloud narrower and the predictions better.

## 2. Equally many reviews, narrow against wide clouds: failed for play, passed for thumbs

| Clouds | Width | Recall@20 | EASE on the same players | Popularity on the same players | Thumbs ROC-AUC |
|---|---|---|---|---|---|
| Narrow half | 0.48 | 0.132 | 0.145 | 0.044 | 0.816 |
| Wide half | 0.51 | 0.171 | 0.186 | 0.069 | 0.801 |

Players with narrow clouds were expected to be predicted better. For play they are predicted **worse**.

- They are harder for every model: EASE and popularity drop on them too. They play more niche games.
- The VAE is not relatively better on them either (91% to 92% of EASE's score in both halves).
- So between players with equally many reviews, cloud width does not tell who will be predicted well.

## 3. Is the cloud's size honest? Somewhat too small

After 3 random reviews, the player's final spot (from all visible reviews) lands within

- 1 width of the centre 57% of the time (an honest cloud: 68%),
- 2 widths 88% of the time (an honest cloud: 95%).

The clouds are overconfident. They would need to be roughly a quarter wider.

## Added afterwards: the model's confidence in its own top 20

This was not one of the fixed checks. It was added to understand why check 2 failed.

| Players, by confidence | Chance given to the top 20 | Hidden games really in the top 20 |
|---|---|---|
| Least confident fifth | 12.9% | 8.9% |
| | 17.2% | 12.4% |
| | 20.2% | 15.0% |
| | 23.4% | 17.8% |
| Most confident fifth | 29.0% | 21.4% |

Higher confidence does mean more hits, at every step. But the model promises about 1.4 times too much.

## What this means

- **Cloud width measures how much the model has seen of a player.** It is reliable for that.
- **It does not measure how predictable the player is.** For that, use the confidence in the top 20.
