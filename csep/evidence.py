"""Replay of the sonar link and the event field (Sections 3.1 and 3.4).

Every frame is processed causally: the features of frame t use the camera up to t and the sonar received up to t.
"""
from dataclasses import dataclass

import numpy as np

from .config import BEARING_SCALE, FRAMES, PACKET_EVERY, TIME_SCALE

# Column groups of the feature table. K = 4 thresholds; every claim (frame, sector, threshold) is one row.
CAMERA = list(range(0, 6))           # p, free logit, ln d_k - l, k, sector, frame mean of p
HELD = list(range(6, 16))            # held event, age, age of "nothing visible", held event at d_2; the same for the
                                     # left and right neighbour (event, age), then their ages of "nothing visible"
OWN_CHANGE = [16, 17]                # held event minus camera at reception; camera now minus camera at reception
ECHO = list(range(18, 22))           # event field, first component: pooled events at the four thresholds
DISCREPANCY = list(range(22, 26))    # event field, second component: pooled (event - camera at reception)
SUPPORT = list(range(26, 30))        # pooled evidence mass: visible, nothing visible, visible and newer, whole frame
FRAME_WIDE = [30, 31]                # frame-wide pooled event and discrepancy
FIELD = [32, 33, 34, 35]             # range field: pi, eta, mu, sigma (range_field.py)
HELD_BINS = [36, 37, 38]             # range bin held in the sector itself, in its left and in its right neighbour
N_EVIDENCE = 32


@dataclass
class Replay:
    features: np.ndarray             # (n, T, S, K, 32) float32, the columns above
    missing: np.ndarray              # (n, T, S, K) bool, claims that the sonar held at time t does not settle

    @property
    def held_events(self):
        """y of the last visible reception of each sector, nan if there was none: (n, T, S, K)"""
        return self.features[..., 6]

    @property
    def age(self):
        """frames since that reception: (n, T, S), nan if there was none"""
        return self.features[..., 0, 7]

    @property
    def held_bins(self):
        """number of thresholds beyond the held return, 0-4, for the sector and its two neighbours: (n, T, S, 3)"""
        return self.features[..., [6, 10, 12]].sum(-2)


def bearing_kernel(sectors):
    s = np.arange(sectors)
    return np.exp(-np.abs(s[:, None] - s) / BEARING_SCALE)


def _neighbour(x, side):
    """values of the left (side=0) or right (side=2) neighbour, nan at the border; axis 1 is the sector axis"""
    pad = ((0, 0), (1, 1)) + ((0, 0),) * (x.ndim - 2)
    return np.pad(x, pad, constant_values=np.nan)[:, side:side + x.shape[1]]


def replay(episodes, case, sectors_per_packet, delivered=None):
    """Run the receiver over all episodes.

    case        'unsent': every 8 frames a packet carries the longest-unsent sectors
                'blind':  all sectors arrive in every frame, but returns closer than d_1 are invisible
                'both':   packets as in 'unsent', from a sonar with the blind zone
    delivered   (n, packets) bool, which packets arrive; default: all
    """
    data = episodes.dataset
    y_all, p_all = episodes.events, episodes.camera_events
    n, T, S, K = y_all.shape
    assert T == FRAMES
    visible = np.isfinite(episodes.range_m) & (episodes.range_m >= np.exp(episodes.log_d[0]))
    kernel, order = bearing_kernel(S), (np.arange(S) * data.rotation_step) % S / S

    held = np.full((n, S, K), np.nan)            # events of the last visible reception
    camera_then = held.copy()                    # camera probability at that reception
    t_held = np.full((n, S), np.nan)             # its time
    t_nothing = t_held.copy()                    # last reception in which nothing was visible
    t_sent = np.full((n, S), -1e6)
    features = np.empty((n, T, S, K, N_EVIDENCE), np.float32)
    missing = np.zeros((n, T, S, K), bool)
    rows = np.arange(n)[:, None]

    for t in range(T):
        # 1. What arrives in this frame
        got = np.zeros((n, S), bool)
        if case == "blind":
            got[:] = True
        elif t % PACKET_EVERY == 0:
            chosen = np.argsort(-((t - t_sent) + order), axis=1)[:, :sectors_per_packet]
            got[rows, chosen] = True
            t_sent[rows, chosen] = t             # open loop: the rotation goes on after a lost packet
            if delivered is not None:
                got &= delivered[:, t // PACKET_EVERY][:, None]
        known = got & (visible[:, t] if case != "unsent" else True)
        nothing = got & ~known
        y, p = y_all[:, t], p_all[:, t]
        held[known], camera_then[known], t_held[known] = y[known], p[known], t
        t_nothing[nothing] = t

        # 2. Which claims stay open
        missing[:, t] = ~got[..., None]
        missing[:, t, :, 0] |= nothing
        if case == "blind":                      # the four claims of a sector without a return coincide; score d_1
            missing[:, t, :, 1:] = False

        # 3. Evidence for every sector
        features[:, t] = _frame_features(episodes, t, p, held, camera_then, t - t_held, t - t_nothing, kernel)
    return Replay(features, missing)


def _frame_features(episodes, t, p, held, camera_then, age, age_nothing, kernel):
    n, S, K = p.shape

    def column(x):
        return np.broadcast_to(x, (n, S, K))

    decay = np.exp(-np.nan_to_num(age, nan=1e9) / TIME_SCALE)
    decay_nothing = np.exp(-np.nan_to_num(age_nothing, nan=1e9) / TIME_SCALE)
    echo, discrepancy = np.nan_to_num(held), np.nan_to_num(held - camera_then)
    mass, mass_nothing, total = decay @ kernel, decay_nothing @ kernel, decay.sum(1)[:, None, None]
    newer = np.nan_to_num(age, nan=1e9) <= np.nan_to_num(age_nothing, nan=1e9)
    mass_newer = np.where(newer, decay, 0) @ kernel
    with np.errstate(all="ignore"):              # 0 / 0 before the first reception: no evidence, nan
        def pool(value):                         # Equation 7
            return np.einsum("st,ntk->nsk", kernel, decay[..., None] * value) / mass[..., None]
        pooled_echo, pooled_discrepancy = pool(echo), pool(discrepancy)
        frame_echo = (decay[..., None] * echo).sum(1, keepdims=True) / total
        frame_discrepancy = (decay[..., None] * discrepancy).sum(1, keepdims=True) / total

    columns = [p, column(episodes.free_logit[:, t][..., None]), episodes.log_d - episodes.log_range[:, t][..., None],
               column(np.arange(K)), column(np.arange(S)[:, None] / S), column(p.mean(1, keepdims=True))]
    columns += [held, column(age[..., None]), column(age_nothing[..., None]), column(held[..., 1:2]),
                _neighbour(held, 0), column(_neighbour(age, 0)[..., None]),
                _neighbour(held, 2), column(_neighbour(age, 2)[..., None]),
                column(_neighbour(age_nothing, 0)[..., None]), column(_neighbour(age_nothing, 2)[..., None])]
    columns += [held - camera_then, p - camera_then]
    columns += [column(pooled_echo[..., k:k + 1]) for k in range(K)]
    columns += [column(pooled_discrepancy[..., k:k + 1]) for k in range(K)]
    columns += [column(mass[..., None]), column(mass_nothing[..., None]), column(mass_newer[..., None]), column(total)]
    columns += [column(frame_echo), column(frame_discrepancy)]
    return np.stack(columns, -1)
