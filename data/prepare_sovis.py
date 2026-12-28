"""SOVIS: parquet files -> first returns per bearing sector and resized camera images.

    python data/prepare_sovis.py profiles --raw <SOVIS folder> --out work/sovis    # sonar frames -> range profiles
    python data/prepare_sovis.py labels   --raw <SOVIS folder> --out work/sovis    # profiles -> first returns
    python data/prepare_sovis.py images   --raw <SOVIS folder> --out work/sovis    # resized camera frames, 8.3 GB

The 32 sectors divide the camera's horizontal field of view evenly in bearing. A return is the first run of 30 cm
above 1.2 times the open-water floor of the sonar. Three sets of first returns differ only in where that floor
comes from (open-water frames show no seabed in either sensor and lie at least 2 m deep):

    train         training sites A and C, pooled over gains if a gain has fewer than 300 open-water frames;
                  supervises the camera network
    calibration   the same with a limit of 100 frames; reference and sonar input of the calibration episodes
    test          sites E and F: the first 500 open-water frames of the dive itself; later frames are evaluated.
                  Site D never sees open water before the seabed and keeps the floor of the training sites.
"""
import argparse
import io
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from scipy.ndimage import median_filter, uniform_filter1d

SECTORS, DR, MAX_RANGE = 32, 0.05, 12.0
IMAGE_SIZE, STRIDE, MIN_DEPTH = (224, 392), 2, 2.0
R_MIN, RUN_M, SMOOTH_M, MARGIN, FLOOR_PERCENTILE = 0.7, 0.3, 0.25, 0.2, 95
FLOOR_FRAMES, GAP_MS = 500, 10_000                  # on-site floor of the test dives, and the pause after it
RANGES = (np.arange(int(MAX_RANGE / DR)) + 0.5) * DR
META = ["frame_id", "session", "site", "frame_index", "sonar_mode", "sonar_range_resolution_m", "sonar_gain_percent",
        "sonar_speed_of_sound_mps", "depth_m", "water_temperature_c", "camera_tilt_deg", "seabed_in_camera",
        "seabed_in_sonar", "sonar_repeat", "sonar_ping_id", "timestamp_utc"]


# --- sonar frames -> range profiles -----------------------------------------------------------------------------------

def column_to_bearing(x, half_view=40.0, centre=920.0, k=0.1):
    """Camera column to bearing in degrees, from the dataset's camera model"""
    u = (np.asarray(x, float) - centre) / centre
    return half_view * u * (1 + k * (1 - u ** 2))


EDGES = np.linspace(column_to_bearing(0), column_to_bearing(1725), SECTORS + 1)


def sound_speed(temperature, depth, salinity=33.0):
    """Mackenzie (1981), m/s"""
    T, D, S = temperature, depth, salinity
    return (1448.96 + 4.591 * T - 5.304e-2 * T ** 2 + 2.374e-4 * T ** 3 + 1.340 * (S - 35) + 1.630e-2 * D
            + 1.675e-7 * D ** 2 - 1.025e-2 * T * (S - 35) - 7.139e-13 * T * D ** 3)


def decode(blob, mode):
    return np.asarray(Image.open(io.BytesIO(blob["bytes"])).convert(mode))


def rows(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
        yield from batch.to_pylist()


def sector_profile(row, bearings):
    """Median over the beams of each sector in 5 cm range bins; 255 marks bins beyond the sonar's range"""
    image = decode(row["sonar"], "L").astype(np.float32)                         # (range bins, beams)
    correction = sound_speed(row["water_temperature_c"], max(row["depth_m"], 0)) / row["sonar_speed_of_sound_mps"]
    ranges = (np.arange(len(image)) + 0.5) * row["sonar_range_resolution_m"] * correction
    source = np.interp(RANGES, ranges, np.arange(len(image)), right=np.nan)
    inside = ~np.isnan(source)
    low = np.floor(np.nan_to_num(source)).astype(int)
    weight = (np.nan_to_num(source) - low)[:, None]
    resampled = (1 - weight) * image[low] + weight * image[np.minimum(low + 1, len(image) - 1)]
    resampled[~inside] = np.nan
    sector = np.digitize(bearings[row["sonar_mode"]], EDGES) - 1
    median = np.stack([np.median(resampled[:, sector == s], 1) for s in range(SECTORS)]).astype(np.float32)
    return np.nan_to_num(median, nan=255).clip(0, 255).astype(np.uint8)


def profile_file(raw, out, limit, path):
    target = out / "profiles" / f"{path.parent.name}_{path.stem}.npz"
    if target.exists():
        return target.name
    table = np.loadtxt(raw / "calibration" / "sonar_bearings.csv", delimiter=",", skiprows=1)
    bearings, profiles, meta = {1: table[:, 1], 2: table[:, 2]}, [], []
    for i, row in enumerate(rows(path, META + ["sonar"])):
        if limit is not None and i >= limit:
            break
        profiles.append(sector_profile(row, bearings))
        meta.append([row[k] for k in META])
    columns = {k: np.array([m[i] for m in meta]) for i, k in enumerate(META)}
    columns["timestamp_utc"] = columns["timestamp_utc"].astype("datetime64[ms]").astype(np.int64)
    np.savez_compressed(target, profile=np.stack(profiles), split=np.array([path.parent.name] * len(profiles)),
                        **columns)
    return target.name


def frame_files(raw):
    return sorted((raw / "data" / "frames").glob("*/*.parquet"))


def make_profiles(raw, out, workers, limit):
    (out / "profiles").mkdir(parents=True, exist_ok=True)
    files = frame_files(raw)
    with ProcessPoolExecutor(workers) as pool:
        for i, name in enumerate(pool.map(partial(profile_file, raw, out, limit), files)):
            print(f"{i + 1}/{len(files)} {name}", flush=True)


def load_profiles(out):
    parts = []
    for path in sorted((out / "profiles").glob("*.npz")):
        with np.load(path) as z:
            parts.append({k: z[k] for k in z.files})
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.lexsort((data["frame_index"], data["session"]))
    return {k: v[order] for k, v in data.items()}


# --- range profiles -> first returns ----------------------------------------------------------------------------------

def gain_step(gain):
    return np.where(gain >= 95, 100, np.where(gain >= 85, 90, np.where(gain >= 75, 80, 70)))


def smooth(profile):
    beyond = profile == 255
    x = profile.astype(np.float32)
    x[beyond] = np.nan
    return uniform_filter1d(np.nan_to_num(x), int(round(SMOOTH_M / DR)), axis=-1), beyond


def open_water(data):
    return ~data["seabed_in_sonar"] & ~data["seabed_in_camera"] & (data["depth_m"] >= MIN_DEPTH)


def floor_of(data, index):
    """95th percentile per range bin over the sectors and frames of index"""
    x, beyond = smooth(data["profile"][index])
    x[beyond] = np.nan
    with np.errstate(all="ignore"):
        return np.nanpercentile(x.reshape(-1, x.shape[-1]), FLOOR_PERCENTILE, axis=0)


def fit_floors(data, water, min_frames):
    """One floor per sonar mode and gain step; gain steps with too few frames share the floor of their mode"""
    floors, gain = {}, gain_step(data["sonar_gain_percent"])
    for mode in (1, 2):
        for step in (70, 80, 90, 100):
            use = water & (data["sonar_mode"] == mode) & (gain == step)
            if use.sum() < min_frames:
                use = water & (data["sonar_mode"] == mode)
            floors[mode, step] = floor_of(data, np.flatnonzero(use)[::max(1, use.sum() // 4000)])
    return floors


def detect(data, floors, index):
    """First return of every sector in metres; inf without a return, R_MIN if the echo already covers R_MIN"""
    out = np.empty((len(index), SECTORS), np.float32)
    run, first = int(round(RUN_M / DR)), int(round(R_MIN / DR))
    mode, gain = data["sonar_mode"], gain_step(data["sonar_gain_percent"])
    for chunk in np.array_split(np.arange(len(index)), max(1, len(index) // 2000)):
        j = index[chunk]
        x, beyond = smooth(data["profile"][j])
        threshold = np.stack([floors[m, g] for m, g in zip(mode[j], gain[j])])[:, None] * (1 + MARGIN)
        with np.errstate(invalid="ignore"):                                      # no floor at a range: no detection
            hit = (x > threshold) & ~beyond
        starts = uniform_filter1d(hit.astype(np.float32), run, axis=-1, origin=-(run // 2)) >= 0.999
        starts[..., :first] = False
        onset = starts.argmax(-1)
        already = (onset == first) & hit[..., first - 1]
        out[chunk] = np.where(~starts.any(-1), np.inf, np.where(already, R_MIN, (onset + 0.5) * DR))
    return out


def test_ranges(data, calibration):
    """On-site floors for the dives at E and F. Returns the ranges and which frames may be evaluated."""
    out, evaluate = calibration.copy(), data["site"] == "D"
    time, gain, water = data["timestamp_utc"], gain_step(data["sonar_gain_percent"]), open_water(data)
    for site in "EF":
        here = data["site"] == site
        frames = np.flatnonzero(water & here)
        frames = frames[np.argsort(time[frames], kind="stable")][:FLOOR_FRAMES]
        if len(frames) == 0:
            continue
        mode, step = data["sonar_mode"][frames][0], gain[frames][0]
        assert (data["sonar_mode"][frames] == mode).all() and (gain[frames] == step).all()
        index = np.flatnonzero(here & (gain == step) & (data["sonar_mode"] == mode))
        out[index] = detect(data, {(mode, step): floor_of(data, frames)}, index)
        evaluate |= here & (time > time[frames].max() + GAP_MS)
    return out, evaluate


def sonar_pitch(raw, data):
    """Sonar tilt in degrees, up positive, from the raw pings; median over about 1 s"""
    out = np.full(len(data["session"]), np.nan, np.float32)
    for path in sorted((raw / "data" / "raw_pings").glob("*.parquet")):
        pings = pq.read_table(path, columns=["session", "ping_id", "timestamp_utc", "pitch_deg"]).to_pandas()
        pings = pings.sort_values("timestamp_utc")
        pitch = pings.pitch_deg.to_numpy(float).copy()
        pitch[np.abs(pitch) > 90] = np.nan
        pitch = median_filter(np.nan_to_num(pitch, nan=np.nanmedian(pitch)), size=15, mode="nearest")
        lookup = dict(zip(pings.ping_id.to_numpy(), -pitch))
        index = np.flatnonzero(data["session"] == pings.session.iloc[0])
        out[index] = [lookup.get(i, np.nan) for i in data["sonar_ping_id"][index]]
    return out


def make_labels(raw, out):
    data = load_profiles(out)
    water = open_water(data) & (data["split"] == "train")
    everything = np.arange(len(water))
    train = detect(data, fit_floors(data, water, 300), everything)
    calibration = detect(data, fit_floors(data, water, 100), everything)
    test, evaluate = test_ranges(data, calibration)
    keep = np.zeros(len(water), bool)                                            # every second frame below 2 m
    usable = (data["depth_m"] >= MIN_DEPTH) & ~data["sonar_repeat"]
    for session in np.unique(data["session"]):
        keep[np.flatnonzero(usable & (data["session"] == session))[::STRIDE]] = True
    tilt = np.stack([data["camera_tilt_deg"] / 30, np.nan_to_num(sonar_pitch(raw, data) / 30)], 1).astype(np.float32)
    np.savez(out / "labels.npz", range_train=train[keep], range_calibration=calibration[keep], range_test=test[keep],
             evaluate=evaluate[keep], tilt=tilt[keep],
             **{k: data[k][keep] for k in ("frame_id", "session", "site", "split", "frame_index")})
    print(f"{keep.sum()} frames; sectors with a return: " + ", ".join(
        f"{site} {np.isfinite(test[keep & (data['site'] == site)]).mean():.1%}" for site in np.unique(data["site"])))


# --- camera frames ----------------------------------------------------------------------------------------------------

def image_file(wanted, path):
    names, images = [], []
    for row in rows(path, ["frame_id", "camera"]):
        if row["frame_id"] in wanted:
            image = Image.fromarray(decode(row["camera"], "RGB")).resize(IMAGE_SIZE[::-1], Image.BILINEAR)
            names.append(row["frame_id"])
            images.append(np.asarray(image))
    return names, images


def make_images(raw, out, workers):
    with np.load(out / "labels.npz") as z:
        position = {name: i for i, name in enumerate(z["frame_id"])}
    images = np.lib.format.open_memmap(out / "images.npy", "w+", np.uint8, (len(position), *IMAGE_SIZE, 3))
    done = 0
    with ProcessPoolExecutor(workers) as pool:
        for names, part in pool.map(partial(image_file, set(position)), frame_files(raw)):
            for name, image in zip(names, part):
                images[position[name]] = image
            done += len(names)
            print(f"{done}/{len(position)}", flush=True)
    images.flush()
    assert done == len(position)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("profiles", "labels", "images"))
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, help="profiles only: first frames of each file, for a quick check")
    args = parser.parse_args()
    if args.step == "profiles":
        make_profiles(args.raw, args.out, args.workers, args.limit)
    elif args.step == "labels":
        make_labels(args.raw, args.out)
    else:
        make_images(args.raw, args.out, args.workers)
