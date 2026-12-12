# Plain autoencoder results

10 random settings were tried on validation players, with the same data and scoring code as the baselines.
The chosen one is the best at spotting thumbs down among the settings whose Recall@20 is within 5% of the best.
It was then scored once on test players. Compare with [baselines.md](baselines.md): EASE 0.165 Recall@20, averages 0.824 ROC-AUC.

| Validation Recall@20 | Validation ROC-AUC | Test Recall@20 | Test NDCG@20 | Test ROC-AUC | Test PR-AUC | Epochs | Training time | GPU memory |
|---|---|---|---|---|---|---|---|---|
| 0.154 | 0.826 | 0.152 | 0.086 | 0.828 | 0.531 | 11 | 59 s | 0.84 GB |

Settings: hidden=300, latent=32, hide=0.488, lr=0.000689, like_weight=0.131, dropout=0.464, weight_decay=4e-05

The GPU memory shown is too high: it includes the models of earlier tries. This is fixed in the code, but the tuning was not run again.
