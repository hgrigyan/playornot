"""How we score every model, so that all of them are judged in exactly the same way."""
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate_ranking(score_chunk, visible, hidden, k=20, chunk=4096):
    """Average Recall@k and NDCG@k over the players who have hidden games. See ranking_per_player."""
    return {name: float(values.mean()) for name, values in ranking_per_player(score_chunk, visible, hidden, k, chunk).items()}


def ranking_per_player(score_chunk, visible, hidden, k=20, chunk=4096):
    """Recall@k and NDCG@k for each player who has hidden games.

    score_chunk(visible_rows, first_row) returns one score per game for those players.
    Games a player has already reviewed are never recommended.
    Recall divides by min(k, number of hidden games), so having more hidden games than slots is not punished.
    """
    discount = 1 / np.log2(np.arange(2, k + 2))
    recalls, ndcgs = [], []
    for start in range(0, visible.shape[0], chunk):
        seen = visible[start:start + chunk]
        scores = np.array(score_chunk(seen, start), dtype=np.float64)
        scores[seen.nonzero()] = -np.inf
        top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
        top = np.take_along_axis(top, np.argsort(-np.take_along_axis(scores, top, 1), axis=1), 1)
        truth = hidden[start:start + chunk].toarray() > 0
        hits = np.take_along_axis(truth, top, 1)
        slots = np.minimum(truth.sum(1), k)
        keep = slots > 0
        recalls.append(hits.sum(1)[keep] / slots[keep])
        ndcgs.append((hits @ discount)[keep] / np.cumsum(discount)[slots[keep] - 1])
    return {"recall": np.concatenate(recalls), "ndcg": np.concatenate(ndcgs)}


def player_weighted_auc(player, disliked, score):
    """ROC-AUC for "is this a thumbs down?", where every player counts the same, however many reviews they have."""
    return float(roc_auc_score(disliked, score, sample_weight=_player_weights(player)))


def player_weighted_pr_auc(player, disliked, score):
    """Average precision for "is this a thumbs down?", every player counting the same.

    Guessing scores the share of thumbs down (about 0.15), not 0.5 as with ROC-AUC.
    """
    return float(average_precision_score(disliked, score, sample_weight=_player_weights(player)))


def _player_weights(player):
    return 1 / np.bincount(player)[player]
