"""Train the camera network and write its predictions (needs a GPU with 6 GB).

    python scripts/train_camera.py --dataset Eilat --fold 0 --seed 0 --labels work/eilat --out work/camera
    python scripts/train_camera.py --dataset Eilat --fold deploy --seed 0 --labels work/eilat --out work/camera

--fold k trains on the other two calibration folds and predicts fold k; --fold deploy trains on all three and
predicts the test sites. Every dataset needs folds 0, 1, 2 and deploy, each with seeds 0, 1, 2.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "data")]
from csep.camera import CameraNet, loss_function, optimiser, predict, to_batch  # noqa: E402
from prepare_eilat import SESSIONS  # noqa: E402

BATCH = 32
EPOCHS = {"Eilat": 6, "SOVIS": 5}
SOVIS_FOLDS = (("2024-07-10_13-33-22", "2024-07-09_17-34-05"),
               ("2024-07-09_17-04-02", "2024-07-09_15-09-42", "2024-07-10_10-52-25"),
               ("2024-07-09_15-22-33", "2024-07-09_15-37-26", "2024-07-09_15-51-01", "2024-07-09_17-35-22"))


def eilat_data(folder, fold):
    """-> training sets [(images, tilt, ranges, index)], prediction set (images, tilt, index)"""
    def session(name):
        with np.load(folder / f"{SESSIONS[name]}_labels.npz") as z:
            ranges = z["range_m"]
        return np.load(folder / f"{SESSIONS[name]}_images.npy", mmap_mode="r"), None, ranges, np.arange(len(ranges))
    calibration = ["E1", "E2", "E3"]
    held_out = "E4" if fold == "deploy" else calibration[int(fold)]
    images, tilt, _, index = session(held_out)
    return [session(s) for s in calibration if s != held_out], (images, tilt, index)


def sovis_data(folder, fold):
    with np.load(folder / "labels.npz") as z:
        split, session, tilt, ranges = z["split"], z["session"], z["tilt"], z["range_train"]
    images = np.load(folder / "images.npy", mmap_mode="r")
    train, target = split == "train", split == "test"
    if fold != "deploy":
        target = train & np.isin(session, SOVIS_FOLDS[int(fold)])
        train = train & ~target
    return [(images, tilt, ranges, np.flatnonzero(train))], (images, tilt, np.flatnonzero(target))


def epoch_batches(sets):
    """Shuffled batches; each batch comes from one session, sessions in random order"""
    queues = []
    for images, tilt, ranges, index in sets:
        order = np.random.permutation(index)
        queues.append([(images, tilt, ranges, np.sort(order[i:i + BATCH])) for i in range(0, len(order), BATCH)])
    while any(queues):
        k = np.random.choice([i for i, q in enumerate(queues) if q])
        yield queues[k].pop(0)


def train(net, sets, epochs, device):
    opt, schedule = optimiser(net, epochs * sum(-(-len(s[3]) // BATCH) for s in sets))
    start = time.time()
    for epoch in range(epochs):
        net.train()
        losses = []
        for images, tilt, ranges, index in epoch_batches(sets):
            t = None if tilt is None else torch.from_numpy(tilt[index]).to(device)
            with torch.autocast(device, dtype=torch.bfloat16):
                output = net(to_batch(images, index, True, device), t)
            loss = loss_function(output.float(), torch.from_numpy(ranges[index]).to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
            losses.append(loss.item())
        print(f"epoch {epoch + 1}/{epochs} loss {np.mean(losses):.3f} ({(time.time() - start) / 60:.1f} min)",
              flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("Eilat", "SOVIS"), required=True)
    parser.add_argument("--fold", choices=("0", "1", "2", "deploy"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="default: 6 on Eilat, 5 on SOVIS")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sets, (images, tilt, index) = (eilat_data if args.dataset == "Eilat" else sovis_data)(args.labels, args.fold)
    net = CameraNet(images.shape[1:3], sets[0][2].shape[1], tilt=tilt is not None).to(device)
    train(net, sets, args.epochs or EPOCHS[args.dataset], device)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{args.dataset}_{args.fold if args.fold == 'deploy' else 'fold' + args.fold}_{args.seed}"
    np.savez(args.out / f"{name}.npz", index=index, prediction=predict(net, images, tilt, index))
    torch.save(net.state_dict(), args.out / f"{name}.pt")
    print("saved", name)
