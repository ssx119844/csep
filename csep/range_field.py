"""The range field: a Gaussian process with the camera as its mean (Section 3.4, Equations 5 and 6).

State: z = d_2 / range, a dimensionless inverse range; "no return" is z -> 0. Two facts of imaging geometry are
linear in z and enter as covariance terms. A planar surface seen at a fixed elevation obeys
z = a cos(theta) + b sin(theta) + c, and the inverse range of a monocular network is right up to a scale.
"""
import numpy as np
from scipy.stats import norm

from .config import LOCAL_VAR, PLANE_VAR, RESIDUAL_STD, SCALE_VAR, TIME_SCALE
from .evidence import bearing_kernel


def inverse_range_bins(thresholds):
    """Thresholds, midpoints and quantisation variances of the five range bins in z, from the farthest bin to the
    nearest; the nearest bin is closed at range d_1 / 2."""
    z_k = thresholds[1] / thresholds
    edges = np.r_[0, z_k[::-1], 2 * z_k[0]]
    return z_k, (edges[1:] + edges[:-1]) / 2, np.diff(edges) ** 2 / 12


def range_field(episodes, replayed, scale=SCALE_VAR, plane=PLANE_VAR, local=LOCAL_VAR, use_camera=True):
    """Posterior of z in every sector and frame, and what it implies for the four events.

    Returns (n, T, S, K, 4) float32: pi = P(range < d_k), eta = normalised margin, mu, sigma.
    use_camera=False gives the sonar-only field: zero prior mean and no scale term.
    """
    held, age_all = replayed.held_events, replayed.age
    n, T, S, K = held.shape
    z_k, midpoint, bin_variance = inverse_range_bins(np.exp(episodes.log_d))
    x = episodes.camera_inverse_range
    if not use_camera:
        x, scale = np.zeros_like(x), 0.0
    theta = episodes.dataset.bearing_radians
    basis = np.stack([np.cos(theta), np.sin(theta), np.ones(S)], 1)
    static = plane * basis @ basis.T + local * bearing_kernel(S)
    mu, sigma = np.zeros((n, T, S), np.float32), np.zeros((n, T, S), np.float32)
    rows, diagonal = np.arange(n)[:, None], np.arange(S)

    for t in range(T):
        age = age_all[:, t].astype(float)
        seen = np.isfinite(age)
        age = np.where(seen, age, 0)
        held_bin = np.nan_to_num(held[:, t]).sum(-1).astype(int)
        x_now, x_then = x[:, t], x[rows, (t - age).astype(int), diagonal[None]]

        # Covariance among the held observations; unseen sectors become independent dummies with zero weight
        among = static + scale * x_then[:, :, None] * x_then[:, None]
        among = among * np.exp(-np.abs(age[:, :, None] - age[:, None]) / TIME_SCALE)
        among = among * (seen[:, :, None] & seen[:, None])
        among[:, diagonal, diagonal] += np.where(seen, bin_variance[held_bin] + RESIDUAL_STD ** 2, 1.0)
        # ... and between the targets (all sectors, now) and the observations
        cross = (static + scale * x_now[:, :, None] * x_then[:, None]) * np.exp(-age / TIME_SCALE)[:, None]
        cross = cross * seen[:, None]

        discrepancy = np.where(seen, midpoint[held_bin] - x_then, 0)
        solved = np.linalg.solve(among, np.concatenate([discrepancy[..., None], cross.transpose(0, 2, 1)], -1))
        mu[:, t] = x_now + np.einsum("nso,no->ns", cross, solved[..., 0])
        prior = np.diag(static) + scale * x_now ** 2
        sigma[:, t] = np.sqrt(np.maximum(prior - np.einsum("nso,nos->ns", cross, solved[..., 1:]), 1e-6))

    eta = (mu[..., None] - z_k) / np.sqrt(sigma[..., None] ** 2 + RESIDUAL_STD ** 2)
    ones = np.ones(K)
    return np.stack([norm.cdf(eta), eta, mu[..., None] * ones, sigma[..., None] * ones], -1).astype(np.float32)
