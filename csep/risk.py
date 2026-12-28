"""Risk control: the episode-level fixed-sequence test (Section 3.6, Algorithm 1)."""
import numpy as np
from scipy.stats import t as student_t

from .config import COVERAGE_GRID, DELTA, RISK_LEVELS


def uncertainty(q):
    """u = min(q, 1 - q), the posterior error probability of the more likely answer"""
    return np.minimum(q, 1 - q)


def episode_counts(u, wrong, missing, thresholds):
    """Certified claims and wrong certified claims, per episode and candidate threshold."""
    certified = np.zeros((len(u), len(thresholds)))
    errors = np.zeros_like(certified)
    for i in range(len(u)):
        values, bad = u[i][missing[i]].ravel(), wrong[i][missing[i]].ravel()
        slot = np.searchsorted(thresholds, values)
        certified[i] = np.cumsum(np.bincount(slot, minlength=len(thresholds) + 1)[:-1])
        errors[i] = np.cumsum(np.bincount(slot, bad, minlength=len(thresholds) + 1)[:-1])
    return certified, errors


def calibrate(q_list, y_list, missing_list, levels=RISK_LEVELS, delta=DELTA):
    """Threshold tau for every risk level; certify a claim if u <= tau. tau = -1 certifies nothing.

    The lists hold one array per calibration fold, (episodes, T, S, K). Candidate thresholds are visited from the
    most to the least selective. Each one tests H0: E[errors - alpha * certified] >= 0 over episodes with a
    one-sided t test at level delta, and the first failure ends the sequence.
    """
    u = [episode for q in q_list for episode in uncertainty(q)]
    wrong = [episode for q, y in zip(q_list, y_list) for episode in (q > 0.5) != y]
    missing = [episode for m in missing_list for episode in m]
    candidates = np.quantile(np.concatenate([a[b].ravel() for a, b in zip(u, missing)]), COVERAGE_GRID)
    certified, errors = episode_counts(u, wrong, missing, candidates)
    n = len(u)
    tau = {}
    for alpha in levels:
        excess = errors - alpha * certified
        bound = excess.mean(0) + student_t.ppf(1 - delta, n - 1) * excess.std(0, ddof=1) / np.sqrt(n)
        failed = np.flatnonzero(~(bound < 0))
        last = (failed[0] if len(failed) else len(candidates)) - 1
        tau[alpha] = float(candidates[last]) if last >= 0 else -1.0
    return tau


def count(q, y, missing, tau):
    """Per episode: claims, certified, wrong, true obstacles, correctly certified obstacles -> (5, n)"""
    certified = (uncertainty(q) <= tau) & missing
    answer = q > 0.5

    def total(x):
        return x.sum((1, 2, 3)).astype(float)
    return np.stack([total(missing), total(certified), total(certified & (answer != y)), total(missing & y),
                     total(certified & y & answer)])
