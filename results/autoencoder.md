# Plain autoencoder results

10 random settings were tried on validation players, with the same data and scoring code as the baselines.
The chosen one is the best at spotting thumbs down among the settings whose Recall@20 is within 5% of the best.
It was then scored once on test players. Compare with [baselines.md](baselines.md): EASE 0.165 Recall@20, averages 0.824 ROC-AUC.

| Validation Recall@20 | Validation ROC-AUC | Test Recall@20 | Test NDCG@20 | Test ROC-AUC | Test PR-AUC | Epochs | Training time | GPU memory |
|---|---|---|---|---|---|---|---|---|
| 0.144 | 0.804 | 0.142 | 0.080 | 0.807 | 0.486 | 11 | 55 s | 0.56 GB |

Settings: hidden=300, latent=200, hide=0.439, lr=0.000409, like_weight=0.986
