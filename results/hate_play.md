# Can the VAE warn you about games you will sink hours into and still hate?

Hate-play = a thumbs down for a game the player still played a lot (at least twice the typical playtime, in the game's
top 25%, and at least 2 hours). For 61,633 test players, every model guesses it for their latest 20% of reviews: 227,152
reviews, of which 4,947 (2.2%) are hate-play. The winning rule (`hate_play_rule.json`) was fixed from measured noise
before the test run. No model may see how long a player played their older games, except the last one.

| | PR-AUC (guessing: 0.024) | Is it personal? (guessing: 0.5) | ROC-AUC | Right in the 1% flagged first |
|---|---|---|---|---|
| **VAE** (mean of 3 trained models) | **0.122** | **0.707** | 0.837 | 18.5% |
| Averages, tuned | 0.112 | 0.662 | 0.834 | 15.3% |
| Each game's own hate-play rate | 0.088 | 0.500 | 0.795 | 12.6% |
| *Averages, peeking at hours (not allowed)* | *0.133* | *0.697* | *0.847* | *21.1%* |

**The VAE wins on both measures.** Against the averages it leads by 0.010 in PR-AUC (needed: more than 0.0035) and by
0.045 in "is it personal?" (needed: more than 0.006), with each of the 3 trained VAEs.

- *Is it personal?* Take two people who played the same game, one of whom hate-played it. The VAE gives that one the
  higher chance 71% of the time.
- With the player's hours, simple averages would reach a higher PR-AUC than the VAE. Those hours include play after the
  cut-off, so this is peeking. It shows how strong a signal hours are.

## Can you trust the percentages?

On average, yes: in the fifth of reviews with the highest chances, the VAE promises 7.5% and 7.4% really are hate-play.
For its strongest warnings, no (checked on validation players):

| Strongest warnings | Promised | Really hate-play | Disliked: promised / real | Played a lot if disliked: promised / real |
|---|---|---|---|---|
| 100 | 41% | 19% | 80% / 74% | 52% / 26% |
| 500 | 31% | 20% | 78% / 73% | 41% / 28% |
| 2,000 | 24% | 17% | 74% / 69% | 34% / 24% |
| 10,000 | 15% | 13% | 64% / 62% | 25% / 21% |

It is good at "you will dislike this", and too sure about "and you will still play it a lot".

## Its ten strongest warnings on test players

One per player and one per game, picked by the code and not by hand. Two of ten were right. Nine of ten were disliked.

| Warned about | Chance | Disliked? | Hours (needed for "a lot") | Hate-play? |
|---|---|---|---|---|
| NARAKA: BLADEPOINT | 78% | yes | 3 of 122 | no |
| Higurashi When They Cry Hou - Ch.1 Onikakushi | 60% | yes | 15 of 23 | no |
| Olympic Games Tokyo 2020 – The Official Video Game™ | 55% | yes | 1 of 5 | no |
| Hammerting | 54% | no | 17 of 45 | no |
| FEMINAZI: The Triggering | 54% | yes | 0 of 4 | no |
| Assassin's Creed Valhalla | 53% | yes | 1 of 61 | no |
| Retirement Simulator | 53% | yes | 9 of 8 | **yes** |
| Sniper Elite 5 | 51% | yes | 2 of 53 | no |
| Resident Evil Re:Verse | 51% | yes | 5 of 5 | **yes** |
| Sword and Fairy Inn 2 | 50% | yes | 15 of 30 | no |
