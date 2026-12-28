"""Episodes: what the camera network says and what the full sonar would have said.

An episode file `<dataset>_<seed>.npz` is the interface between the camera network and the receiver.
For each part j (0, 1, 2: calibration folds, 3: test sites) it holds, with n episodes, T frames, S sectors,

    range_j       (n, T, S)  range of the first sonar return in metres, inf if there is none
    log_range_j   (n, T, S)  camera: predicted log range
    free_logit_j  (n, T, S)  camera: logit of "no return within range"
    site_j        (n,)       site or session of the episode

The calibration folds hold out-of-fold camera predictions: no network predicts a session it was trained on.
"""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .config import DATASETS, FRAMES, LOG_RANGE_SCALE, Dataset

PARTS = (0, 1, 2, 3)
CALIBRATION, TEST = (0, 1, 2), 3


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


@dataclass
class Episodes:
    dataset: Dataset
    range_m: np.ndarray
    log_range: np.ndarray
    free_logit: np.ndarray
    site: np.ndarray

    def __len__(self):
        return len(self.range_m)

    @property
    def log_d(self):
        return np.log(np.asarray(self.dataset.thresholds, float))

    @property
    def events(self):
        """y: is the first return closer than d_k?  (n, T, S, K), bool"""
        return self.range_m[..., None] < np.asarray(self.dataset.thresholds, float)

    @property
    def camera_events(self):
        """p: the camera's probability of the same event (Equation 3)"""
        margin = self.log_d - self.log_range[..., None]
        return sigmoid(-self.free_logit)[..., None] * sigmoid(margin / LOG_RANGE_SCALE)

    @property
    def camera_inverse_range(self):
        """x: expected inverse range in units of 1 / d_2, zero where the camera expects no return (Equation 3)"""
        d2 = np.exp(self.log_d)[1]
        return sigmoid(-self.free_logit) * np.minimum(d2 * np.exp(-self.log_range), 3)

    def subset(self, index):
        fields = ("range_m", "log_range", "free_logit", "site")
        return replace(self, **{f: getattr(self, f)[index] for f in fields})


def load_episodes(folder, dataset, seed):
    """The three calibration folds and the test sites, as a list of four Episodes."""
    with np.load(Path(folder) / f"{dataset}_{seed}.npz") as z:
        return [Episodes(DATASETS[dataset], z[f"range_{j}"], z[f"log_range_{j}"], z[f"free_logit_{j}"],
                         z[f"site_{j}"]) for j in PARTS]


def cut_runs(runs):
    """Index arrays of contiguous frames -> (n, T) indices of non-overlapping episodes."""
    return np.array([run[i:i + FRAMES] for run in runs for i in range(0, len(run) - FRAMES + 1, FRAMES)])
