"""Boosted trees over the feature table (Section 3.5)."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

MAX_CLAIMS = 240_000       # training claims in total, drawn evenly from the training folds


def fit_trees(sessions, model):
    """sessions: the training folds (receivers.Session); model: receivers.TreeModel"""
    x, y = [], []
    for session in sessions:
        claims = np.flatnonzero(session.missing)
        size = min(MAX_CLAIMS // len(sessions), len(claims))
        claims = np.random.default_rng(0).choice(claims, size, replace=False)
        x.append(session.rows(model, claims))
        y.append(session.episodes.events.reshape(-1)[claims])
    trees = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=100,
                                           random_state=0)
    return trees.fit(np.concatenate(x), np.concatenate(y))


def predict_trees(trees, session, model):
    """Posterior of every missing claim, (n, T, S, K); settled claims get 0."""
    q = np.zeros(session.missing.shape, np.float32)
    claims = np.flatnonzero(session.missing)
    for part in np.array_split(claims, len(claims) // 200_000 + 1):
        if len(part):
            q.reshape(-1)[part] = trees.predict_proba(session.rows(model, part))[:, 1]
    return q
