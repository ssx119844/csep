"""Run every configuration of the paper: 18 primary ones and 18 further payloads.

    python scripts/run_all.py --episodes episodes --runs runs

Finished configurations are skipped, so an interrupted run can be restarted. --only limits the run to one dataset,
--tree-jobs and --network-jobs set how many run side by side. If PyTorch lives in another environment, pass its
interpreter as --network-python.
"""
import argparse
import itertools
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csep.config import CASES, DATASETS, SECTOR_DIVISOR, SEEDS  # noqa: E402
from csep.receivers import NETWORKS  # noqa: E402
from csep.runs import run_name  # noqa: E402

SCRIPT = Path(__file__).with_name("run_receivers.py")


def configurations(datasets):
    primary = itertools.product(datasets, SEEDS, CASES, [SECTOR_DIVISOR])
    payload = itertools.product(datasets, SEEDS, ["unsent"], [32, 16, 4])
    return [*primary, *payload]


def networks_done(runs, config):
    needed = NETWORKS if config[3] == SECTOR_DIVISOR else ["csep"]
    return all((runs / f"{run_name(*config)}_net_{m}.npz").exists() for m in needed)


def call(args, config, stage):
    dataset, seed, case, divisor = config
    python = args.network_python if stage == "networks" else sys.executable
    command = [python, str(SCRIPT), "--dataset", dataset, "--seed", str(seed), "--case", case, "--divisor",
               str(divisor), "--episodes", str(args.episodes), "--runs", str(args.runs), "--stage", stage]
    log = args.runs / f"{run_name(*config)}_{stage}.log"
    with open(log, "w") as f:
        code = subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, env=os.environ).returncode
    print(f"{run_name(*config)} {stage}: {'done' if code == 0 else f'FAILED, see {log}'}", flush=True)
    return code == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--only", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--tree-jobs", type=int, default=2)
    parser.add_argument("--network-jobs", type=int, default=1)
    parser.add_argument("--network-python", default=sys.executable)
    args = parser.parse_args()
    args.runs.mkdir(parents=True, exist_ok=True)

    def trees_then_networks(config):
        if networks_done(args.runs, config):
            return True
        inputs = args.runs / f"{run_name(*config)}_inputs.npz"
        if not inputs.exists() and not call(args, config, "trees"):
            return False
        return network_pool.submit(call, args, config, "networks")

    with ThreadPoolExecutor(args.network_jobs) as network_pool, ThreadPoolExecutor(args.tree_jobs) as tree_pool:
        results = list(tree_pool.map(trees_then_networks, configurations(args.only)))
        failed = sum(not (r if isinstance(r, bool) else r.result()) for r in results)
    sys.exit(f"{failed} configurations failed" if failed else 0)
