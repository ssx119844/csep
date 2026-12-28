"""Prediction files written by scripts/run_receivers.py.

`<dataset>_<seed>_<case>_<divisor>.npz` holds, for the parts j = 0-3 (calibration folds, test sites), the events y_j,
the open claims missing_j, the age of the held sonar age_j, the returns range_j and one posterior tree_<model>_j per
tree model. `..._net_<network>.npz` holds the posteriors of one network. Calibration folds are out of fold.
"""
from pathlib import Path

import numpy as np

from .config import RISK_LEVELS, SECTOR_DIVISOR
from .episodes import CALIBRATION, PARTS, TEST
from .receivers import RECEIVERS, fuse
from .risk import calibrate, count


def run_name(dataset, seed, case, divisor=SECTOR_DIVISOR):
    return f"{dataset}_{seed}_{case}_{divisor}"


def save(path, compress=True, **arrays):
    """Write to a temporary file first, so that an interrupted run never leaves a file that looks finished."""
    part = path.with_name(path.stem + ".part.npz")
    (np.savez_compressed if compress else np.savez)(part, **arrays)
    part.replace(path)


class Run:
    def __init__(self, folder, dataset, seed, case, divisor=SECTOR_DIVISOR):
        self.folder, self.name = Path(folder), run_name(dataset, seed, case, divisor)
        self.file = np.load(self.folder / f"{self.name}.npz")
        self.y = [self.file[f"y_{j}"] for j in PARTS]
        self.missing = [self.file[f"missing_{j}"] for j in PARTS]
        self.site = self.file["site"]

    def age(self, part=TEST):
        """frames since the sector was last received, inf before its first reception"""
        age = self.file[f"age_{part}"]
        return np.where(np.isfinite(age), age, np.inf)

    def posterior(self, receiver):
        """list of the four parts"""
        tree, network = RECEIVERS[receiver]
        trees = [{tree: self.file[f"tree_{tree}_{j}"].astype(np.float32)} if tree else {} for j in PARTS]
        networks = [{} for _ in PARTS]
        if network:
            with np.load(self.folder / f"{self.name}_net_{network}.npz") as z:
                networks = [{network: z[f"net_{network}_{j}"].astype(np.float32)} for j in PARTS]
        return [fuse(receiver, a, b) for a, b in zip(trees, networks)]

    def thresholds(self, q, levels=RISK_LEVELS):
        return calibrate(*[[v[j] for j in CALIBRATION] for v in (q, self.y, self.missing)], levels=levels)

    def counts(self, receiver, levels=RISK_LEVELS):
        """{alpha: (5, episodes) counts at the test sites}"""
        q = self.posterior(receiver)
        tau = self.thresholds(q, levels)
        return {a: count(q[TEST], self.y[TEST], self.missing[TEST], tau[a]) for a in levels}
