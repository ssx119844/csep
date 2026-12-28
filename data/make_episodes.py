"""Labels and camera predictions -> episode files, the input of the receiver.

    python data/make_episodes.py --dataset Eilat --labels work/eilat --camera work/camera --out episodes
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csep.config import FRAMES  # noqa: E402
from csep.episodes import cut_runs  # noqa: E402
from prepare_eilat import SESSIONS  # noqa: E402

MAX_FRAME_GAP = 6                        # SOVIS: a larger step of the frame index starts a new run


def part(prediction, range_m, runs, site):
    """prediction (N, 2, S): log range, no-return logit"""
    index = cut_runs(runs)
    return dict(range=range_m[index].astype(np.float32), log_range=prediction[index, 0],
                free_logit=prediction[index, 1], site=site[index[:, 0]])


def eilat(labels, camera, seed):
    for j, (name, session) in enumerate(SESSIONS.items()):
        with np.load(labels / f"{session}_labels.npz") as z:
            range_m, sample = z["range_m"], z["sample_index"]
        with np.load(camera / f"Eilat_{'deploy' if j == 3 else f'fold{j}'}_{seed}.npz") as z:
            prediction = z["prediction"]
        runs = np.split(np.arange(len(sample)), np.flatnonzero(np.diff(sample) != 1) + 1)
        yield part(prediction, range_m, runs, np.full(len(sample), name))


def sovis(labels, camera, seed):
    with np.load(labels / "labels.npz") as z:
        frame = {k: z[k] for k in z.files}
    for j in range(4):
        with np.load(camera / f"SOVIS_{'deploy' if j == 3 else f'fold{j}'}_{seed}.npz") as z:
            index, prediction = z["index"], z["prediction"]
        range_m = frame["range_test" if j == 3 else "range_calibration"][index]
        session, number = frame["session"][index], frame["frame_index"][index]
        order = np.lexsort((number, session))
        if j == 3:                                                               # frames after the on-site floor
            order = order[frame["evaluate"][index][order]]
        runs = []
        for s in np.unique(session[order]):
            own = order[session[order] == s]
            runs += np.split(own, np.flatnonzero(np.diff(number[own]) > MAX_FRAME_GAP) + 1)
        yield part(prediction, range_m, runs, frame["site"][index])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("Eilat", "SOVIS"), required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        parts = list((eilat if args.dataset == "Eilat" else sovis)(args.labels, args.camera, seed))
        np.savez_compressed(args.out / f"{args.dataset}_{seed}.npz",
                            **{f"{k}_{j}": v for j, p in enumerate(parts) for k, v in p.items()})
        print(args.dataset, seed, "episodes per part:", [len(p["range"]) for p in parts], f"of {FRAMES} frames")
