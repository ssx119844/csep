"""A small synthetic dataset with the statistics that the method relies on. For the quickstart and the tests only.

The scene is a smooth field of ranges over bearing and time. The camera sees it with a slowly varying error in scale
and has the right "no return" areas most of the time. No result of the paper uses these data.
"""
import numpy as np
from scipy.ndimage import gaussian_filter

from .config import DATASETS, FRAMES
from .episodes import Episodes


def smooth_noise(rng, episodes, sectors, scale):
    noise = gaussian_filter(rng.normal(size=(episodes, FRAMES, sectors)), (0, *scale), mode="nearest")
    return noise / noise.std()


def make_episodes(dataset="SOVIS", episodes=8, seed=0):
    rng, data = np.random.default_rng(seed), DATASETS[dataset]
    shape = (episodes, data.sectors)
    centre = np.log(data.thresholds[1])
    log_range = centre + 0.45 + 0.5 * smooth_noise(rng, *shape, (12, 3))
    empty = smooth_noise(rng, *shape, (12, 3)) > 1.2
    camera_error = 0.3 * smooth_noise(rng, *shape, (24, 8)) + 0.08 * rng.normal(size=log_range.shape)
    return Episodes(data, np.where(empty, np.inf, np.exp(log_range)).astype(np.float32),
                    (log_range + camera_error).astype(np.float32),
                    np.where(empty, 2.0, -3.0).astype(np.float32) + rng.normal(size=log_range.shape).astype(np.float32),
                    np.array(["synthetic"] * episodes))
