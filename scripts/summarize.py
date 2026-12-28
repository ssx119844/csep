"""Thresholds, certified claims and errors of all runs -> one summary file, from which paper/ makes tables and figures.

    python scripts/summarize.py --runs runs --out results/summary.npz

Keys are joined with "|":
    counts|dataset|case|divisor|seed|receiver|alpha   (5, episodes)  claims, certified, wrong, obstacles, announced
    threshold|dataset|case|seed|alpha                 (K, 6)  CSEP by d_k: the same five, then obstacles called clear
    age|dataset|seed|receiver                         (5, 2)  claims and certified claims by age of the held sonar
    curve|dataset|case|seed|receiver                  (2, 200)  coverage and error in percent, for every threshold
    site|dataset                                      (episodes,)  test site of each episode
"""
import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csep.config import CASES, DATASETS, RISK_LEVELS, SECTOR_DIVISOR, SEEDS  # noqa: E402
from csep.episodes import TEST  # noqa: E402
from csep.receivers import MAIN, RECEIVERS  # noqa: E402
from csep.risk import count, uncertainty  # noqa: E402
from csep.runs import Run, run_name  # noqa: E402

AGE_GROUPS = (0, 8, 24, 48, 128, np.inf)         # frames; the last group holds sectors without a reception so far
PAYLOAD_RECEIVERS = ("csep", "field_trees", "local")


def curve(q, y, missing, points=200):
    """Error among the most certain claims, at evenly spaced coverages"""
    order = np.argsort(uncertainty(q)[missing])
    errors = np.cumsum(((q > 0.5) != y)[missing][order])
    n = np.linspace(0, len(order), points + 1).astype(int)[1:]
    return np.stack([100 * n / len(order), 100 * errors[n - 1] / n])


def by_threshold(q, y, missing, tau):
    certified = (uncertainty(q) <= tau) & missing
    answer = q > 0.5
    groups = (missing, certified, certified & (answer != y), missing & y, certified & y & answer,
              certified & y & ~answer)
    return np.stack([g.sum((0, 1, 2)) for g in groups], 1)


def by_age(q, missing, age, tau):
    certified = (uncertainty(q) <= tau) & missing
    group = np.digitize(age, AGE_GROUPS[1:-1])
    return np.array([[missing[group == g].sum(), certified[group == g].sum()] for g in range(5)])


def summarize(job):
    folder, dataset, case, divisor, seed = job
    run, out, primary = Run(folder, dataset, seed, case, divisor), {}, divisor == SECTOR_DIVISOR
    y, missing = run.y[TEST], run.missing[TEST]
    for receiver in RECEIVERS if primary else PAYLOAD_RECEIVERS:
        q = run.posterior(receiver)
        tau, q = run.thresholds(q), q[TEST]
        for alpha in RISK_LEVELS:
            out[f"counts|{dataset}|{case}|{divisor}|{seed}|{receiver}|{alpha}"] = count(q, y, missing, tau[alpha])
            if receiver == "csep" and primary:
                out[f"threshold|{dataset}|{case}|{seed}|{alpha}"] = by_threshold(q, y, missing, tau[alpha])
        if primary and receiver in MAIN:
            out[f"curve|{dataset}|{case}|{seed}|{receiver}"] = curve(q, y, missing)
            if case == "unsent":
                out[f"age|{dataset}|{seed}|{receiver}"] = by_age(q, missing, run.age(), tau[0.02])
    out[f"site|{dataset}"] = run.site
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    jobs = [(args.runs, d, c, SECTOR_DIVISOR, s) for d, c, s in itertools.product(DATASETS, CASES, SEEDS)]
    jobs += [(args.runs, d, "unsent", v, s) for d, v, s in itertools.product(DATASETS, (32, 16, 4), SEEDS)]
    absent = [run_name(d, s, c, v) for _, d, c, v, s in jobs if not (args.runs / f"{run_name(d, s, c, v)}.npz").exists()]
    if absent:
        sys.exit("missing runs: " + ", ".join(absent))
    summary = {}
    with ProcessPoolExecutor(args.jobs) as pool:
        for part in pool.map(summarize, jobs):
            summary |= part
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **summary)
    print(f"{len(summary)} entries -> {args.out}")
