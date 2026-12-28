"""Eilat: raw recordings -> first returns per bearing sector and resized camera images.

    python data/prepare_eilat.py --raw <folder with the session folders> --out work/eilat

Writes per session <session>_labels.npz (range_m, sample_index) and <session>_images.npy (uint8 memmap).
The sonar comes as 130-degree fan images; their geometry was measured from the images: apex (271, 298.5) px and
299 px for the 15 m range setting. Intensity is the sum over the colour map, which is monotone in the palette.
"""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, uniform_filter1d

SESSIONS = {"E1": "20221211_133252", "E2": "20221212_095821", "E3": "20221212_141308", "E4": "20221213_102542"}
IMAGE_SIZE = (224, 364)
APEX_X, APEX_Y, RADIUS_PX, RADIUS_M, HALF_ANGLE = 271.0, 298.5, 299.0, 15.0, np.deg2rad(65)
SECTORS, RAYS = 64, 4
R_MIN, DR = 2.0, 0.05                    # m; the near-field ringing band ends below 2 m

THETA = np.linspace(-HALF_ANGLE, HALF_ANGLE, SECTORS * RAYS)
RANGES = np.arange(R_MIN, RADIUS_M, DR)
_T, _R = np.meshgrid(THETA, RANGES, indexing="ij")
COLUMN = APEX_X + (_R / RADIUS_M * RADIUS_PX) * np.sin(_T)
ROW = APEX_Y - (_R / RADIUS_M * RADIUS_PX) * np.cos(_T)


def polar(path):
    """(rays, ranges) intensities in [0, 1]"""
    fan = np.asarray(Image.open(path), dtype=np.float32).sum(2) / 765.0
    return map_coordinates(fan, [ROW, COLUMN], order=1, mode="constant")


def otsu(x, bins=128):
    counts, edges = np.histogram(x, bins=bins)
    counts, centre = counts.astype(float), (edges[:-1] + edges[1:]) / 2
    below = np.cumsum(counts)
    above = below[-1] - below
    moment = np.cumsum(counts * centre)
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (moment[-1] * below / below[-1] - moment) ** 2 / (below * above)
    return centre[np.nanargmax(between)]


def first_return(image, smooth_m=0.4, run_m=0.5, min_contrast=0.04):
    """Range of the first extended echo (bottom or object) per sector, inf if there is none.

    A return starts a run of run_m metres above the Otsu threshold of the frame and directly follows a bin below
    it. Frames whose two Otsu classes differ by less than min_contrast have no return.
    """
    profile = uniform_filter1d(image.reshape(SECTORS, RAYS, -1).mean(1), int(round(smooth_m / DR)), axis=1)
    threshold = otsu(profile.ravel())
    low, high = profile[profile <= threshold], profile[profile > threshold]
    if len(low) == 0 or len(high) == 0 or high.mean() - low.mean() < min_contrast:
        return np.full(SECTORS, np.inf, np.float32)
    run = int(round(run_m / DR))
    hit = (profile > threshold).astype(np.float32)
    starts = uniform_filter1d(hit, run, axis=1, origin=-(run // 2)) >= 0.999
    onset = np.zeros_like(starts)
    onset[:, 1:] = starts[:, 1:] & (hit[:, :-1] < 0.5)
    return np.where(onset.any(1), RANGES[onset.argmax(1)], np.inf).astype(np.float32)


def filenames(folder, sensor):
    with open(folder / sensor / f"{sensor}.csv", newline="") as f:
        return [row["filename"] for row in csv.DictReader(f)]


def camera_image(path):
    return np.asarray(Image.open(path).convert("RGB").resize(IMAGE_SIZE[::-1], Image.BILINEAR))


def prepare(folder, out, limit=None, workers=6):
    """samples.json pairs every camera frame with the sonar frame of the same time"""
    samples = json.loads((folder / "samples.json").read_text())["samples"]
    sonar, camera = filenames(folder, "sonar"), filenames(folder, "camera")
    index = [i for i, s in enumerate(samples) if (folder / "sonar" / sonar[s["sonar"][0]]).exists()][:limit]
    images = np.lib.format.open_memmap(out / f"{folder.name}_images.npy", mode="w+", dtype=np.uint8,
                                       shape=(len(index), *IMAGE_SIZE, 3))
    with ThreadPoolExecutor(workers) as pool:
        ranges = list(pool.map(lambda i: first_return(polar(folder / "sonar" / sonar[samples[i]["sonar"][0]])), index))
        for k, image in enumerate(pool.map(lambda i: camera_image(folder / "camera" / camera[samples[i]["camera"][0]]),
                                           index)):
            images[k] = image
    images.flush()
    ranges = np.stack(ranges)
    np.savez(out / f"{folder.name}_labels.npz", range_m=ranges, sample_index=np.array(index))
    print(f"{folder.name}: {len(index)} frames, {np.isfinite(ranges).mean():.1%} of the sectors with a return")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sessions", nargs="+", default=list(SESSIONS), choices=list(SESSIONS))
    parser.add_argument("--limit", type=int, help="only the first frames of each session, for a quick check")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.sessions:
        prepare(args.raw / SESSIONS[name], args.out, args.limit)
