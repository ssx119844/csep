"""Access to results/summary.npz, shared by tables.py and figures.py"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from csep.config import RISK_LEVELS, SEEDS  # noqa: E402

RESULTS = ROOT / "results"
RUNS = [("Eilat", "blind"), ("Eilat", "unsent"), ("Eilat", "both"), ("SOVIS", "blind"), ("SOVIS", "unsent")]
CASE_NAMES = {"blind": "Blind zone", "unsent": "Unsent", "both": "Both"}


class Summary:
    def __init__(self, path):
        with np.load(path) as z:
            self.data = {k: z[k] for k in z.files}

    def counts(self, dataset, case, receiver, alpha, divisor=8):
        """(seeds, 5, episodes)"""
        return np.stack([self.data[f"counts|{dataset}|{case}|{divisor}|{s}|{receiver}|{alpha}"] for s in SEEDS])

    def rates(self, dataset, case, receiver, alpha, divisor=8):
        return rates(self.counts(dataset, case, receiver, alpha, divisor).sum(-1))


def rates(totals):
    """(seeds, 5+) totals -> error, coverage, announced obstacles in percent: means over seeds. The error is averaged
    over the seeds that certified claims; None if there is none."""
    with np.errstate(all="ignore"):
        error = 100 * totals[:, 2] / totals[:, 1]
        announced = 100 * totals[:, 4] / totals[:, 3]
    error = error[np.isfinite(error)]
    return error.mean() if len(error) else None, np.mean(100 * totals[:, 1] / totals[:, 0]), announced.mean()


def coverage_difference(a, b, seed=0, samples=4000):
    """Difference in coverage of two receivers in points, with a 95% bootstrap interval over test episodes.

    a, b: (seeds, 5, episodes) counts; seeds are averaged first, episodes are resampled in pairs."""
    a, b = a.mean(0), b.mean(0)

    def difference(index):
        return 100 * (a[1][index].sum(-1) / a[0][index].sum(-1) - b[1][index].sum(-1) / b[0][index].sum(-1))
    n = a.shape[1]
    resampled = difference(np.random.default_rng(seed).integers(0, n, (samples, n)))
    return difference(np.arange(n)), *np.quantile(resampled, [0.025, 0.975])


def interpolated_payload(summary, dataset, alpha, receiver="csep", baseline="local"):
    """Payload in bits at which the baseline reaches the coverage of the receiver at its smallest payload"""
    sectors = {"Eilat": 64, "SOVIS": 32}[dataset]
    divisors = (32, 16, 8, 4)
    bits = [48 * sectors // v for v in divisors]
    reached = np.maximum.accumulate([summary.rates(dataset, "unsent", baseline, alpha, v)[1] for v in divisors])
    target = summary.rates(dataset, "unsent", receiver, alpha, divisors[0])[1]
    needed = 2 ** np.interp(target, reached, np.log2(bits)) if reached[0] < target <= reached[-1] else None
    return bits[0], target, needed


__all__ = ["RISK_LEVELS", "SEEDS", "RESULTS", "ROOT", "RUNS", "CASE_NAMES", "Summary", "rates", "coverage_difference",
           "interpolated_payload"]
