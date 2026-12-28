"""CSEP and its baselines: which evidence each receiver sees and which learners it averages.

All receivers share the claims, the replay and the episode test. Each one is fitted separately for every
missing-sonar case and payload.
"""
from dataclasses import dataclass

import numpy as np

from .episodes import sigmoid
from .evidence import (CAMERA, DISCREPANCY, ECHO, FIELD, FRAME_WIDE, HELD, HELD_BINS, N_EVIDENCE, OWN_CHANGE, SUPPORT,
                       replay)
from .range_field import range_field

EVIDENCE = list(range(N_EVIDENCE))       # camera, held sonar and the complete event field
SONAR_EVIDENCE = [3, 4] + HELD + ECHO + SUPPORT + FRAME_WIDE[:1]


@dataclass(frozen=True)
class TreeModel:
    columns: tuple
    field: str = None                    # range field that fills the FIELD columns


TREES = {
    "csep": TreeModel(tuple(EVIDENCE + FIELD), "full"),
    "plain_field": TreeModel(tuple(EVIDENCE + FIELD), "plain"),      # covariance without scale and plane terms
    "event": TreeModel(tuple(EVIDENCE)),
    "sonar": TreeModel(tuple(SONAR_EVIDENCE + FIELD), "sonar"),
    "camera": TreeModel(tuple(CAMERA)),
    "local": TreeModel(tuple(CAMERA + HELD + HELD_BINS)),
    "echo": TreeModel(tuple(CAMERA + HELD + ECHO + SUPPORT + FRAME_WIDE[:1])),
    "discrepancy": TreeModel(tuple(CAMERA + HELD + OWN_CHANGE + DISCREPANCY + SUPPORT + FRAME_WIDE[1:])),
}
FIELDS = {
    "full": {},
    "plain": dict(scale=0.0, plane=0.0),
    "sonar": dict(use_camera=False),
}
NETWORKS = {"csep": "full", "plain_field": "plain", "event": None, "sonar": "sonar", "camera": None}   # -> range field

# receiver -> (tree model, network); the posterior is their average in logits (Section 3.5)
RECEIVERS = {
    "csep": ("csep", "csep"),
    "sonar": ("sonar", "sonar"),
    "camera": ("camera", "camera"),
    "local": ("local", None),                  # camera and nearby sonar, no propagation
    "event_trees": ("event", None),            # ablation: event field
    "field_trees": ("csep", None),             # ablation: event and range field
    "event_network": ("event", "event"),       # ablation: network without a range field
    "plain_field": ("plain_field", "plain_field"),
    "echo_trees": ("echo", None),              # one component of the event field
    "discrepancy_trees": ("discrepancy", None),
    "network_only": (None, "csep"),
}
MAIN = ("csep", "sonar", "camera", "local")


def logit(q):
    q = np.clip(q.astype(np.float32), 1e-3, 1 - 1e-3)
    return np.log(q / (1 - q))


def average(q_trees, q_network):
    return 1 / (1 + np.exp(-(logit(q_trees) + logit(q_network)) / 2))


def fuse(receiver, trees, networks):
    """trees, networks: name -> posterior array"""
    tree, network = RECEIVERS[receiver]
    if network is None:
        return trees[tree]
    if tree is None:
        return networks[network]
    return average(trees[tree], networks[network])


def network_inputs(network, base, field):
    """(inputs, margin) of a network. base: (..., 18) camera and sonar inputs, field: (..., 6) or None."""
    inputs = base.copy()
    if network == "camera":
        inputs[..., 9:17] = 0
    if network == "sonar":
        inputs[..., :9] = 0
    if field is None:
        return inputs, np.zeros(inputs.shape[:-1] + (4,), np.float16)
    return np.concatenate([inputs, field], -1), field[..., :4]


class Session:
    """One set of episodes after the replay, with what the learners need."""

    def __init__(self, episodes, case, sectors_per_packet, fields=("full",), delivered=None):
        self.episodes = episodes
        self.replayed = replay(episodes, case, sectors_per_packet, delivered)
        self.fields = {name: range_field(episodes, self.replayed, **FIELDS[name]) for name in fields}

    @property
    def missing(self):
        return self.replayed.missing

    def rows(self, model, claims):
        """Features that a tree model reads for the given claims, (claims, columns). claims: flat indices"""
        columns = np.array(model.columns)
        x = self.replayed.features.reshape(-1, N_EVIDENCE)[claims][:, columns[columns < N_EVIDENCE]]
        parts = [x]
        if model.field:
            parts.append(self.fields[model.field].reshape(-1, len(FIELD))[claims])
        if HELD_BINS[0] in model.columns:
            bins = self.replayed.held_bins.reshape(-1, len(HELD_BINS))
            parts.append(bins[claims // self.missing.shape[-1]])                 # the same for the four thresholds
        return np.concatenate(parts, -1)

    def field_inputs(self, name):
        """6 network inputs of a range field: eta at the four thresholds, mu, sigma"""
        g = self.fields[name]
        return np.concatenate([np.clip(g[..., 1], -6, 6), g[..., 0, 2:4]], -1).astype(np.float16)

    def base_inputs(self):
        """18 network inputs from the camera and the held sonar"""
        e, f = self.episodes, self.replayed.features
        S = f.shape[2]
        age, age_nothing = f[..., 0, 7], f[..., 0, 8]
        held_bin = np.nan_to_num(f[..., 6]).sum(-1).astype(int)

        def decay(a):
            return np.exp(-np.nan_to_num(a, nan=1e9) / 32)[..., None]
        columns = [e.camera_events,                                              # 0-3
                   np.clip(f[..., 2], -4, 4),                                    # 4-7   ln d_k - predicted log range
                   sigmoid(-e.free_logit)[..., None],                            # 8     probability of a return
                   np.eye(5)[held_bin] * np.isfinite(age)[..., None],            # 9-13  held range bin, one-hot
                   decay(age), decay(age_nothing),                               # 14-15
                   (np.nan_to_num(age, nan=1e9) == 0)[..., None],                # 16    received in this frame
                   np.broadcast_to(np.abs(np.linspace(-1, 1, S))[:, None], held_bin.shape + (1,))]
        return np.concatenate(columns, -1).astype(np.float16)
