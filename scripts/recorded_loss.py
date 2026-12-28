"""Replay recorded packet losses on the Eilat calibration sessions (Section 4.4, Table S8). Trees only.

    python scripts/recorded_loss.py --episodes episodes --links work/links.npz --out runs/recorded_loss.json

Every episode draws one recorded link and a random starting second; a packet arrives if the link was up in that
second. Independent losses with the same mean per link serve as a comparison. Models and thresholds come from the
same sessions without loss, with out-of-fold predictions throughout.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csep.config import EILAT, FRAMES, PACKET_EVERY, RISK_LEVELS, SECTOR_DIVISOR, SEEDS  # noqa: E402
from csep.episodes import CALIBRATION, load_episodes  # noqa: E402
from csep.receivers import TREES, Session  # noqa: E402
from csep.risk import calibrate, count  # noqa: E402
from csep.trees import fit_trees, predict_trees  # noqa: E402

FRAME_PERIOD, EPISODE_SECONDS = 0.21, 27
GROUPS = {"0-10%": (0, .1), "10-30%": (.1, .3), "30-60%": (.3, .6), "60-100%": (.6, 1)}      # mean loss of the link


def deliveries(links, episodes, group, rng):
    """(recorded, independent) arrival of every packet: two (episodes, packets) bool arrays"""
    loss, seconds = 1 - links.mean(1), links.shape[1]
    candidates = np.flatnonzero((loss > GROUPS[group][0]) & (loss <= GROUPS[group][1]))
    link = rng.choice(candidates, episodes)
    start = rng.integers(0, seconds - EPISODE_SECONDS, episodes)[:, None] + rng.random((episodes, 1))
    second = (start + np.arange(0, FRAMES, PACKET_EVERY) * FRAME_PERIOD).astype(int)
    recorded = links[link[:, None], np.minimum(second, seconds - 1)] == 1
    return recorded, rng.random(recorded.shape) >= loss[link][:, None]


def run(job):
    folder, link_file, seed = job
    with np.load(link_file) as z:
        links = z["state"]
    parts = load_episodes(folder, "Eilat", seed)[:3]
    sectors, model = EILAT.sectors // SECTOR_DIVISOR, TREES["csep"]
    y = [p.events for p in parts]
    clean = [Session(p, "unsent", sectors) for p in parts]
    trees = [fit_trees([clean[i] for i in folds], model) for folds in ((1, 2), (0, 2), (0, 1))]
    q = [predict_trees(trees[j], clean[j], model) for j in CALIBRATION]
    tau = calibrate(q, y, [s.missing for s in clean])

    def score(posteriors, missing):
        """pooled over the three sessions: alpha -> [claims, certified, wrong]"""
        return {str(a): sum(count(posteriors[j], y[j], missing[j], tau[a])[:3].sum(1) for j in CALIBRATION).tolist()
                for a in RISK_LEVELS}
    out = {"none": dict(loss=0.0, counts=score(q, [s.missing for s in clean]))}
    del clean
    for group in GROUPS:
        arrivals = [deliveries(links, len(p), group, np.random.default_rng(1000 * seed + j))
                    for j, p in enumerate(parts)]
        for i, kind in enumerate(("recorded", "independent")):
            posteriors, missing = [], []
            for j in CALIBRATION:
                lossy = Session(parts[j], "unsent", sectors, delivered=arrivals[j][i])
                posteriors.append(predict_trees(trees[j], lossy, model))
                missing.append(lossy.missing)
            lost = 1 - np.concatenate([a[i] for a in arrivals]).mean()
            out[f"{group} {kind}"] = dict(loss=float(lost), counts=score(posteriors, missing))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--links", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(run, [(args.episodes, args.links, s) for s in SEEDS]))
    args.out.write_text(json.dumps(results))
    for group in results[0]:
        row = []
        for a in RISK_LEVELS:
            c = np.array([r[group]["counts"][str(a)] for r in results])
            row.append(f"{np.mean(100 * c[:, 2] / c[:, 1]):.2f}/{np.mean(100 * c[:, 1] / c[:, 0]):.1f}")
        print(f"{group:20s} loss {100 * np.mean([r[group]['loss'] for r in results]):3.0f}%  error/coverage at "
              f"1, 2, 5%: " + "  ".join(row))
