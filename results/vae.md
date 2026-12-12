# VAE results

10 random settings were tried on validation players, with the same data and scoring code as the baselines.
The chosen one is the best at spotting thumbs down among the settings whose Recall@20 is within 5% of the best.
It was then scored once on test players. Compare with [baselines.md](baselines.md): EASE 0.165 Recall@20, averages 0.824 ROC-AUC.

| Validation Recall@20 | Validation ROC-AUC | Test Recall@20 | Test NDCG@20 | Test ROC-AUC | Test PR-AUC | Epochs | Training time | GPU memory |
|---|---|---|---|---|---|---|---|---|
| 0.150 | 0.823 | 0.147 | 0.083 | 0.824 | 0.524 | 4 | 77 s | 1.51 GB |

Settings: hidden=300, latent=128, hide=0.223, lr=0.00181, like_weight=2.35, dropout=0.441, weight_decay=1.36e-05, beta=0.359, trend_window=30, trend_strength=0

The GPU memory shown is too high: it includes the models of earlier tries. This is fixed in the code, but the tuning was not run again.
