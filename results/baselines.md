# Baseline results

Each method tried 10 random settings, chosen on validation players. Popularity has no settings.
The best setting of each was then scored once on test players, with their latest 20% of reviews hidden
(rounded down, so 18% on average: 2 of 10, 3 of 19).
Validation and Test use the first measure: Recall@20 for play, ROC-AUC for spotting thumbs down (guessing scores 0.5).
Times and memory for EASE and Item-kNN include the table of games reviewed together, which they share.
For PR-AUC, guessing scores the share of thumbs down among the hidden reviews: 0.169.

| Method | Predicts | Validation | Test | Test NDCG@20 | Test PR-AUC | Training time | Peak memory | Best settings |
|---|---|---|---|---|---|---|---|---|
| Popularity | play (Recall@20) | 0.057 | 0.054 | 0.035 |  | 0.0 s | 0.00 GB | none |
| Item-kNN | play (Recall@20) | 0.144 | 0.142 | 0.081 |  | 3.4 s | 0.90 GB | neighbours=188, shrink=54 |
| EASE | play (Recall@20) | 0.165 | 0.165 | 0.095 |  | 4.2 s | 0.90 GB | reg=343 |
| MF (play) | play (Recall@20) | 0.138 | 0.137 | 0.076 |  | 124.8 s | 0.63 GB | factors=32, reg=0.081, alpha=17.6, iterations=15 |
| Averages (MF with 0 factors) | thumbs down (ROC-AUC) | 0.822 | 0.824 |  | 0.525 | 14.6 s | 0.32 GB | factors=0, reg=5.77, iterations=5 |
| MF (thumbs) | thumbs down (ROC-AUC) | 0.810 | 0.812 |  | 0.496 | 77.3 s | 0.34 GB | factors=8, reg=30.3, iterations=10 |
