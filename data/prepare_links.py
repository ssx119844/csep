"""ASUNA: recorded link states of the Werbellin lake experiment -> links.npz

    python data/prepare_links.py --mat berlin.mat --out work/links.npz

The file holds one on/off matrix per topology and modem technology, sampled once per second for 600 s. Links that
never change are dropped, and so are copies of a link that is already in the list.
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.io import loadmat

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mat", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data, links = loadmat(args.mat), []
    for topology in range(1, 6):
        state = data[f"TopMat{topology}"]                                        # (seconds, sender, receiver, modem)
        for modem in range(3):
            for i in range(6):
                for j in range(6):
                    x = state[:, i, j, modem]
                    if i != j and 0 < x.mean() < 1 and not any(np.array_equal(x, seen) for seen in links):
                        links.append(x)
    links = np.array(links)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, state=links)
    print(f"{len(links)} links, mean loss between {1 - links.mean(1).max():.2f} and {1 - links.mean(1).min():.2f}")
