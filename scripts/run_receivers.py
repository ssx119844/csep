"""Fit the receivers of one configuration and predict all claims.

    python scripts/run_receivers.py --dataset Eilat --seed 0 --case blind --episodes episodes --runs runs

Three cross-fitted models score the calibration folds, and one model fitted on all folds scores the test sites. Trees
need scikit-learn, networks need PyTorch; --stage runs them in separate environments if necessary.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csep.config import CASES, DATASETS, SECTOR_DIVISOR  # noqa: E402
from csep.episodes import PARTS, TEST, load_episodes  # noqa: E402
from csep.receivers import FIELDS, NETWORKS, TREES, Session, network_inputs  # noqa: E402
from csep.runs import run_name, save  # noqa: E402

TRAIN_FOLDS = ((1, 2), (0, 2), (0, 1), (0, 1, 2))        # parts on which the model of each part is trained
PAYLOAD_MODELS = ("csep", "local")                       # fitted when the payload is not the primary one
# Posteriors are stored in half precision, except these test predictions, as in the runs behind the paper
SINGLE_PRECISION = {"tree_csep", "tree_plain_field", "tree_event", "net_csep", "net_plain_field"}


def stored(name, part, divisor, q):
    single = part == TEST and divisor == SECTOR_DIVISOR and name in SINGLE_PRECISION
    return q.astype(np.float32 if single else np.float16)


def models_of(divisor, available):
    return [m for m in available if divisor == SECTOR_DIVISOR or m in PAYLOAD_MODELS]


def run_trees(args, name):
    from csep.trees import fit_trees, predict_trees
    parts = load_episodes(args.episodes, args.dataset, args.seed)
    trees = args.models or models_of(args.divisor, TREES)
    networks = [m for m in args.models or models_of(args.divisor, NETWORKS) if m in NETWORKS]
    fields = {TREES[m].field for m in trees} | {NETWORKS[m] for m in networks}
    sectors = DATASETS[args.dataset].sectors // args.divisor
    sessions = [Session(p, args.case, sectors, [f for f in FIELDS if f in fields]) for p in parts]
    out = {"site": parts[TEST].site}
    for j, s in zip(PARTS, sessions):
        out |= {f"y_{j}": s.episodes.events, f"missing_{j}": s.missing, f"age_{j}": s.replayed.age,
                f"range_{j}": s.episodes.range_m}
    for m in trees:
        for j, folds in enumerate(TRAIN_FOLDS):
            q = predict_trees(fit_trees([sessions[i] for i in folds], TREES[m]), sessions[j], TREES[m])
            out[f"tree_{m}_{j}"] = stored(f"tree_{m}", j, args.divisor, q)
    save(args.runs / f"{name}.npz", **out)
    if networks and not args.no_networks:
        inputs = {f"base_{j}": s.base_inputs() for j, s in zip(PARTS, sessions)}
        for f in {NETWORKS[m] for m in networks} - {None}:
            inputs |= {f"{f}_{j}": s.field_inputs(f) for j, s in zip(PARTS, sessions)}
        save(args.runs / f"{name}_inputs.npz", compress=False, networks=networks, **inputs)


def run_networks(args, name):
    from csep.network import fit_network, predict_network, set_seed
    run, path = np.load(args.runs / f"{name}.npz"), args.runs / f"{name}_inputs.npz"
    with np.load(path) as inputs:
        for m in [m for m in inputs["networks"] if not args.models or m in args.models]:
            data = []
            for j in PARTS:
                field = inputs[f"{NETWORKS[m]}_{j}"] if NETWORKS[m] else None
                data.append((*network_inputs(m, inputs[f"base_{j}"], field), run[f"y_{j}"], run[f"missing_{j}"]))
            # The generator runs on across the three folds for these two networks, as in the runs behind the paper
            continuous = m in ("csep", "plain_field") and args.divisor == SECTOR_DIVISOR
            out = {}
            for j, folds in enumerate(TRAIN_FOLDS):
                if j in (0, TEST) or not continuous:
                    set_seed(args.seed)
                net = fit_network([data[i] for i in folds], args.device)
                out[f"net_{m}_{j}"] = stored(f"net_{m}", j, args.divisor, predict_network(net, *data[j][:2]))
            save(args.runs / f"{name}_net_{m}.npz", **out)
    if not args.keep_inputs and not args.models:
        path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=tuple(DATASETS), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--divisor", type=int, default=SECTOR_DIVISOR, choices=(4, 8, 16, 32),
                        help="a packet carries S / divisor sectors")
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--stage", choices=("all", "trees", "networks"), default="all")
    parser.add_argument("--models", nargs="+", choices=tuple(TREES), help="default: all that the payload needs")
    parser.add_argument("--no-networks", action="store_true", help="trees only, no network inputs")
    parser.add_argument("--keep-inputs", action="store_true", help="keep the network inputs (up to 170 MB)")
    parser.add_argument("--device", help="cuda or cpu; default: cuda if available")
    args = parser.parse_args()
    args.runs.mkdir(parents=True, exist_ok=True)
    name, start = run_name(args.dataset, args.seed, args.case, args.divisor), time.time()
    if args.stage in ("all", "trees"):
        run_trees(args, name)
        print(f"{name}: trees done, {time.time() - start:.0f} s", flush=True)
    if args.stage in ("all", "networks") and not args.no_networks:
        run_networks(args, name)
        print(f"{name}: networks done, {time.time() - start:.0f} s", flush=True)
