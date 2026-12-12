# Do the time features help?

Both were checked on validation players, with the same data and scoring code as everything else.

## Recency weighting: no

The winning autoencoder settings were kept fixed and only the half-life changed. The same model without
recency was also trained with three random seeds, to see how much results move by chance alone.

| Half-life | Seed | Validation Recall@20 | Validation ROC-AUC | Validation PR-AUC |
|---|---|---|---|---|
| none | 0 | 0.154 | 0.826 | 0.525 |
| none | 1 | 0.155 | 0.826 | 0.525 |
| none | 2 | 0.158 | 0.825 | 0.525 |
| 4 years | 0 | 0.157 | 0.824 | 0.523 |
| 2 years | 0 | 0.152 | 0.825 | 0.525 |
| 1 year | 0 | 0.150 | 0.824 | 0.524 |
| 6 months | 0 | 0.148 | 0.823 | 0.519 |

- Chance alone moves Recall@20 between 0.154 and 0.158.
- A 4-year half-life stays inside that range, so it makes no difference.
- Shorter half-lives make play predictions worse. Old reviews still say a lot about what a player picks next.
- Thumbs are unaffected.

A full random search with recency added scored lower still (0.142 Recall@20 on test). But it tried completely
different settings, so it was luck as much as recency. This fixed-settings test is the fair one.

## Trend boost: no

Play scores were boosted for games that training players reviewed shortly before each player's cut-off.

- On EASE it lowered Recall@20 at every strength tried. The trend alone scores 0.056, the same as plain popularity (0.057).
- In the autoencoder search, tuning set its strength to 0 in all 10 tries.
- Games released after a cut-off have no earlier reviews, so the trend cannot see them, and must not.
