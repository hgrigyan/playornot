# Can the VAE learn from "I haven't played it"?

The VAE stays frozen. A small extra part (38,402 learned numbers) learns which way each "no" moves the player's cloud.
Without a "no" nothing changes, so all other results stay the same. A "no" here is a game the page asks about that the
player never reviewed. The data has no real refusals.

18,391 test players, 5 known games each, 3 trained VAEs. "Without" means that the refused games are only never suggested.
The rule was written before training (`docs/design.md`), settings were chosen on validation players, and test players were used once.

| "No"s | Recall@20 without | With | Lead, average of 3 VAEs | Lowest end of the three 95% ranges |
|---|---|---|---|---|
| **3, close to the known games** | 0.0903 | 0.0914 | **+0.0012** | +0.0003 |
| 1, close | 0.0866 | 0.0873 | +0.0007 | 0.0000 |
| 8, close | 0.0978 | 0.0992 | +0.0013 | -0.0004 |
| 3, random | 0.0852 | 0.0855 | +0.0002 | -0.0005 |

**Verdict: safe, but not an improvement.** An improvement needed a lead above 0.002. Thumbs and hate-play guesses stay the
same (they move by 0.0003 at most).

- **Only about half of it comes from the "no" itself.** A control that learned from the *shown* games instead gained +0.0006
  in the main situation.
- **It helps more when little is known.** On validation players with 1 known game: +0.0012 to +0.0022 with 3 "no"s, and
  +0.0022 to +0.0047 with 8.
- **Many "no"s must not simply add up.** On validation players, 25 of them made guesses clearly worse (-0.009 to -0.013).
  More than 8 now push no harder than 8, which removed the harm (+0.0002 to +0.0023). This was found after the test run,
  and does not change it, because the test never used more than 8.
- **Limits:** "never reviewed" is not "I refuse to play this", and visitors' real refusals may say more or less.

Settings tried: `learn_no_tuning.csv`. All test scores: `learn_no.csv` and `learn_no_opinions.csv`.
