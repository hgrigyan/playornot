# Which questions teach the VAE a player's taste fastest?

18,391 test players with at least 20 reviews. We hide their latest 30% of reviews, ask up to 10 questions about
the older ones, and check how many of the hidden games are in the VAE's top 20 (Recall@20). Every strategy gets the
same players and the same hidden games, and results are averaged over 3 separately trained VAEs.
The winning rule (`questions_rule.json`) was fixed from measured noise before any strategy was compared:
a lead of more than 0.002 after 5 questions, clearly above zero with each of the 3 VAEs.

![Curves](questions.png)

| After 5 questions | Recall@20 | Thumbs ROC-AUC (second score) |
|---|---|---|
| **Random** | **0.0945** | 0.784 |
| Nearest, then jump (Hayk's rule) | 0.0907 | 0.779 |
| Popular and divisive | 0.0898 | 0.785 |
| VAE's choice (shrink the cloud) | 0.0897 | 0.779 |
| Popular | 0.0872 | 0.782 |
| *No questions at all* | *0.0566* | |
| *EASE, random questions* | *0.0941* | |
| *EASE, popular questions* | *0.0900* | |

**Random questions win against all four others.** The VAE's choice does not beat any of them: it ties with
Hayk's rule, with "popular and divisive", and with "popular". Hayk's rule beats "popular" and ties with the rest.
All pairs are in `questions_pairs.csv`.

## Why (looked at afterwards, on validation players)

| After 5 questions | Cloud width | Distance to the player's final spot | Typical reviews of the asked games | Share disliked |
|---|---|---|---|---|
| *All the player's older games* | | | *4,994* | *15.8%* |
| Random | 0.914 | **3.34** | 4,996 | 15.3% |
| VAE's choice | **0.900** | 3.52 | 1,721 | 18.6% |
| Popular and divisive | 0.914 | 3.64 | 7,550 | 27.6% |
| Nearest, then jump | 0.919 | 3.78 | 11,349 | 13.2% |
| Popular | 0.922 | 3.82 | 21,002 | 14.3% |

- **The VAE's choice does what it was built for:** it makes the smallest clouds. But their centre is further from where
  the player really ends up than with random questions. It becomes *surer* without becoming *more right*.
- **Random questions are a fair sample of the player.** The games they ask about are as popular, and as often disliked,
  as the player's games in general. Every other strategy shows the VAE a distorted picture: mostly hits, mostly niche
  games, or mostly controversial ones. The VAE takes the answers as typical for the player and is misled.
- It was also trained on reviews hidden at random, so random answers are what it knows best. EASE was not, and it also
  does better with random than with popular questions, so training is not the whole story.

## Limits

- **"Random" has a hidden advantage.** We only ask about games the player really reviewed. A random question about any
  of the 5,000 games would get a yes only 0.5% of the time, so in a real chat random questions would be hopeless.
- Hayk's rule was tuned on how far it jumps. All six settings scored within 0.0005 of each other.
- With random questions, the VAE is ahead of EASE for the first 4 questions, level at 5, and behind from 6 on.

*Made at commit 45e2afb, with the VAE from before it learned hate-play. That VAE had the same settings and the same play, thumbs and cloud scores.*
