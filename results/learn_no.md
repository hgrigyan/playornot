# Can the VAE learn from "I haven't played it"?

**No real gain, so the page does not use it.**

The VAE stays frozen. A small extra part learns which way each "no" moves the player's cloud. Without a "no" nothing
changes. A "no" here is a game the page asks about that the player had not reviewed yet. The data has no real refusals.

18,391 test players, 5 known games each, 3 trained VAEs. "Without" means that the refused games are only never suggested.
The rule was written before training (`docs/design.md`) and settings were chosen on validation players.

| "No"s | Recall@20 without | With | Lead, average of 3 VAEs | Lowest end of the three 95% ranges |
|---|---|---|---|---|
| **3, close to the known games** | 0.0782 | 0.0788 | **+0.0007** | -0.0001 |
| 1, close | 0.0816 | 0.0823 | +0.0007 | -0.0001 |
| 8, close | 0.0727 | 0.0730 | +0.0003 | **-0.0011** |
| 3, random | 0.0845 | 0.0848 | +0.0002 | -0.0005 |

- **Not an improvement:** that needed a lead above 0.002.
- **Not safe, by a hair:** no range was allowed to reach below -0.001, and with 8 "no"s one VAE reaches -0.0011.
- Thumbs and hate-play guesses stay the same (they move by 0.0003 at most).
- A control that learned from the *shown* games instead of the "no"s gained +0.0004 in the main situation, about half as
  much. So even the small lead is only partly thanks to the "no"s.

## The first exam was wrong

The first test run gave +0.0012 and "safe", and it was flawed. The "no"s were games the player never reviewed, *not even
among the hidden games the model had to guess*. So every "no" gave part of the answer away. The table above comes from a
second test run, in which a "no" only means "not reviewed by then". In between, two things changed, both decided on
validation players: that exam, and a limit on how hard many "no"s can push (3 per known game, up to 8). The limit makes no
difference in the four situations above.

Settings tried, scored with the first exam: `learn_no_tuning.csv`. All test scores: `learn_no.csv` and `learn_no_opinions.csv`.
