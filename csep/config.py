"""Constants of the method and of the two datasets.

All constants were fixed on the calibration sessions; the test sites use them unchanged.
"""
from dataclasses import dataclass

import numpy as np

# Replay
FRAMES = 128               # frames per episode (27 s on both datasets)
PACKET_EVERY = 8           # frames between two sonar packets
SECTOR_DIVISOR = 8         # primary setting: a packet carries S / 8 of the S sectors

# Propagation (Section 3.4)
BEARING_SCALE = 4.0        # kernel length over bearing, in sectors
TIME_SCALE = 32.0          # kernel length over data age, in frames
SCALE_VAR = 0.25           # camera-scale term of the range-field covariance
PLANE_VAR = 0.25           # planar-surface term
LOCAL_VAR = 0.10           # local term
RESIDUAL_STD = 0.15        # residual standard deviation epsilon, in units of z = d_2 / range

# Camera prior (Section 3.3)
LOG_RANGE_SCALE = 0.2      # width of the logistic around the predicted log range

# Risk control (Section 3.6)
RISK_LEVELS = (0.01, 0.02, 0.05)
DELTA = 0.1                                   # level of the episode test
COVERAGE_GRID = np.linspace(0.1, 1.0, 91)     # candidate thresholds, as coverage on the calibration claims

SEEDS = (0, 1, 2)
CASES = ("blind", "unsent", "both")


@dataclass(frozen=True)
class Dataset:
    name: str
    sectors: int                  # S
    thresholds: tuple             # d_1 < ... < d_4 in metres; d_1 is also the blind-zone radius
    bearings: tuple               # bearing of the first and last sector centre, in degrees
    rotation_step: int            # stride of the interleaved order that breaks ties in the rotation

    @property
    def bearing_radians(self):
        return np.deg2rad(np.linspace(*self.bearings, self.sectors))


EILAT = Dataset("Eilat", 64, (3.0, 4.0, 6.0, 8.0), (-64.2, 64.2), 27)
SOVIS = Dataset("SOVIS", 32, (1.5, 2.0, 3.0, 4.0), (-40.0, 36.0), 13)
DATASETS = {d.name: d for d in (EILAT, SOVIS)}
