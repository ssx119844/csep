"""Typical test frames and one typical episode at the Eilat test site -> results/examples.npz (seed 0, alpha = 2%).

    python paper/pick_examples.py --runs runs --raw <folder with the session folders> --labels work/eilat

For each case, the frame whose coverage is closest to the site means of all four receivers is taken, among frames in
the second half of an episode with 25-75% obstacles and at least 16 missing claims; in the unsent and both cases, a
packet has just arrived. The episode is chosen in the same way among those with 30-85% obstacles at 6 m.
The camera images are from the Eilat dataset (Red Sea, CC BY 4.0, https://doi.org/10.5281/zenodo.12093143).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from summary import RESULTS, ROOT
from csep.config import EILAT, FRAMES, PACKET_EVERY
from csep.episodes import TEST, cut_runs
from csep.receivers import MAIN
from csep.risk import uncertainty
from csep.runs import Run

sys.path.insert(0, str(ROOT / "data"))
from prepare_eilat import SESSIONS  # noqa: E402

ROWS = ("unsent", "unsent", "blind", "both")
FRAMEWORK_EPISODE = 69                   # shown in the overview figure, not repeated here
FAR = 9.0                                # distance that excludes a frame


def certify(run):
    """events, missing claims, posteriors and certified claims of the four receivers at the test site"""
    q, certified = {}, {}
    for m in MAIN:
        posterior = run.posterior(m)
        tau = run.thresholds(posterior)[0.02]
        q[m] = posterior[TEST]
        certified[m] = (uncertainty(q[m]) <= tau) & run.missing[TEST]
    return run.y[TEST], run.missing[TEST], q, certified


def distance(missing, certified, axes):
    """Squared distance of the coverage from the site mean, summed over the receivers"""
    total = missing.sum(axes)
    return sum((c.sum(axes) / np.maximum(total, 1) - c.sum() / missing.sum()) ** 2 for c in certified.values())


def pick_frame(case, y, missing, certified, used):
    d, claims = distance(missing, certified, (2, 3)), missing.sum((2, 3))
    share = (y & missing).sum((2, 3)) / np.maximum(claims, 1)
    d[(share < 0.25) | (share > 0.75) | (claims < 16)] = FAR
    d[:, :FRAMES // 2] = FAR
    if case != "blind":
        d[:, np.arange(FRAMES) % PACKET_EVERY > 0] = FAR
    for episode in used:                                                         # neighbours show the same scene
        d[max(episode - 3, 0):episode + 4] = FAR
    return np.unravel_index(d.argmin(), d.shape)


def camera_image(raw, sample, height=480):
    folder = raw / SESSIONS["E4"]
    samples = json.loads((folder / "samples.json").read_text())["samples"]
    with open(folder / "camera" / "camera.csv", newline="") as f:
        names = [row["filename"] for row in csv.DictReader(f)]
    image = Image.open(folder / "camera" / names[samples[sample]["camera"][0]]).convert("RGB")
    return np.asarray(image.resize((round(image.width * height / image.height), height), Image.LANCZOS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=RESULTS / "examples.npz")
    args = parser.parse_args()
    with np.load(args.labels / f"{SESSIONS['E4']}_labels.npz") as z:
        sample = z["sample_index"]
    frames = cut_runs(np.split(np.arange(len(sample)), np.flatnonzero(np.diff(sample) != 1) + 1))
    runs = {case: Run(args.runs, EILAT.name, 0, case) for case in set(ROWS)}
    results, used, out = {case: certify(run) for case, run in runs.items()}, {FRAMEWORK_EPISODE}, {}
    for n, case in enumerate(ROWS):
        y, missing, q, certified = results[case]
        i, t = pick_frame(case, y, missing, certified, used)
        used.add(int(i))
        out |= {f"{n}|case": case, f"{n}|y": y[i, t], f"{n}|missing": missing[i, t],
                f"{n}|range": runs[case].file[f"range_{TEST}"][i, t],
                f"{n}|image": camera_image(args.raw, int(sample[frames[i, t]]))}
        out |= {f"{n}|q|{m}": q[m][i, t] for m in MAIN} | {f"{n}|certified|{m}": certified[m][i, t] for m in MAIN}
        print(case, "episode", i, "frame", t, "coverage",
              {m: f"{100 * certified[m][i, t].sum() / missing[i, t].sum():.0f}%" for m in MAIN})
    y, missing, q, certified = results["unsent"]
    d, share = distance(missing, certified, (1, 2, 3)), y[..., 2].mean((1, 2))
    d[(share < 0.3) | (share > 0.85)] = FAR
    i = int(d.argmin())
    out |= {"episode|y": y[i], "episode|missing": missing[i]}
    out |= {f"episode|q|{m}": q[m][i] for m in MAIN} | {f"episode|certified|{m}": certified[m][i] for m in MAIN}
    print("episode", i, {m: f"{100 * certified[m][i].sum() / missing[i].sum():.0f}%" for m in MAIN})
    np.savez_compressed(args.out, **out)
