"""The whole receiver on synthetic data, in about one minute on a CPU and without PyTorch.

    python examples/quickstart.py

Fits the tree learner of CSEP and of two baselines on synthetic calibration episodes, sets the thresholds with the
episode test and prints what each receiver certifies on new episodes.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csep.receivers import TREES, Session  # noqa: E402
from csep.risk import calibrate, count  # noqa: E402
from csep.synthetic import make_episodes  # noqa: E402
from csep.trees import fit_trees, predict_trees  # noqa: E402

SECTORS_PER_PACKET = 4

if __name__ == "__main__":
    folds = [make_episodes(episodes=25, seed=s) for s in range(3)]
    test = make_episodes(episodes=25, seed=3)
    sessions = [Session(e, "unsent", SECTORS_PER_PACKET) for e in (*folds, test)]
    y, missing = [s.episodes.events for s in sessions], [s.missing for s in sessions]
    print(f"{missing[3].mean():.0%} of the claims are missing")
    for name in ("csep", "local", "camera"):
        model = TREES[name]
        q = [predict_trees(fit_trees([sessions[i] for i in (0, 1, 2) if i != j], model), sessions[j], model)
             for j in (0, 1, 2)]
        tau = calibrate(q, y[:3], missing[:3])
        q_test = predict_trees(fit_trees(sessions[:3], model), sessions[3], model)
        for alpha in (0.02, 0.05):
            claims, certified, wrong = count(q_test, y[3], missing[3], tau[alpha])[:3].sum(1)
            print(f"  {name:7s} alpha {alpha:.0%}: certifies {certified / claims:6.1%} of them, "
                  f"error {wrong / np.maximum(certified, 1):.2%}")
