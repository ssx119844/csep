"""Calibrate on two calibration folds, test on the third (Section 5.3, unsent case).

    python scripts/leave_one_session_out.py --dataset Eilat --episodes episodes --runs runs

The two calibration folds score each other with models trained on one fold; the third is scored by models trained on
both. Trees need scikit-learn, networks need PyTorch; --stage runs them in separate environments if necessary.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csep.config import DATASETS, RISK_LEVELS, SECTOR_DIVISOR, SEEDS  # noqa: E402
from csep.episodes import CALIBRATION, load_episodes  # noqa: E402
from csep.receivers import TREES, Session, average, network_inputs  # noqa: E402
from csep.risk import calibrate, count  # noqa: E402

PAIRS = {j: tuple(i for i in CALIBRATION if i != j) for j in CALIBRATION}
# training folds -> folds that the model predicts
MODELS = {(i,): [j for j in CALIBRATION if j != i] for i in CALIBRATION} | {PAIRS[j]: [j] for j in CALIBRATION}


def key(train, j):
    return f"{''.join(map(str, train))}_{j}"


def trees(args, seed, path):
    from csep.trees import fit_trees, predict_trees
    parts = load_episodes(args.episodes, args.dataset, seed)[:3]
    sessions = [Session(p, "unsent", DATASETS[args.dataset].sectors // SECTOR_DIVISOR) for p in parts]
    out, model = {}, TREES["csep"]
    for train, targets in MODELS.items():
        fitted = fit_trees([sessions[i] for i in train], model)
        for j in targets:
            out[f"tree_{key(train, j)}"] = predict_trees(fitted, sessions[j], model)
    for j, s in enumerate(sessions):
        out |= {f"y_{j}": s.episodes.events, f"missing_{j}": s.missing, f"base_{j}": s.base_inputs(),
                f"field_{j}": s.field_inputs("full")}
    np.savez(path, **out)


def networks(args, seed, path):
    from csep.network import fit_network, predict_network, set_seed
    out = {}
    with np.load(path) as z:
        data = [(*network_inputs("csep", z[f"base_{j}"], z[f"field_{j}"]), z[f"y_{j}"], z[f"missing_{j}"])
                for j in CALIBRATION]
    for train, targets in MODELS.items():
        set_seed(seed)
        net = fit_network([data[i] for i in train])
        for j in targets:
            out[f"net_{key(train, j)}"] = predict_network(net, *data[j][:2])
    np.savez(path.with_name(path.stem + "_net.npz"), **out)


def report(args, paths):
    folds = {j: [] for j in CALIBRATION}
    for path in paths:
        with np.load(path) as z, np.load(path.with_name(path.stem + "_net.npz")) as n:
            for j, (a, b) in PAIRS.items():
                def q(train, target):
                    return average(z[f"tree_{key(train, target)}"], n[f"net_{key(train, target)}"])
                tau = calibrate([q((b,), a), q((a,), b)], [z[f"y_{a}"], z[f"y_{b}"]],
                                [z[f"missing_{a}"], z[f"missing_{b}"]])
                test = q((a, b), j)
                folds[j].append([count(test, z[f"y_{j}"], z[f"missing_{j}"], tau[r])[:3].sum(1) for r in RISK_LEVELS])
    for j, c in folds.items():
        c = np.array(c)                                                          # (seeds, levels, 3)
        cells = [f"{np.mean(100 * c[:, i, 2] / np.maximum(c[:, i, 1], 1)):.2f}/"
                 f"{np.mean(100 * c[:, i, 1] / c[:, i, 0]):.1f}" for i in range(len(RISK_LEVELS))]
        print(f"{args.dataset}, fold {j} held out: error/coverage at 1, 2, 5%:  " + "  ".join(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=tuple(DATASETS), required=True)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "trees", "networks", "report"), default="all")
    args = parser.parse_args()
    args.runs.mkdir(parents=True, exist_ok=True)
    paths = [args.runs / f"leave_one_out_{args.dataset}_{s}.npz" for s in SEEDS]
    for seed, path in zip(SEEDS, paths):
        if args.stage in ("all", "trees"):
            trees(args, seed, path)
        if args.stage in ("all", "networks"):
            networks(args, seed, path)
    if args.stage in ("all", "report"):
        report(args, paths)
