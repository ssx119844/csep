# CSEP: Cross-Sector Evidence Propagation

Code for the paper *Cross-Sector Evidence Propagation: Risk-Controlled Acoustic–Optical Fusion with Missing
Sonar*.

A camera views the scene densely but misjudges range. An imaging sonar measures range, but a remote receiver gets only a
few bearing sectors of it, and obstacles inside the blind zone stay hidden. CSEP measures the acoustic–optical
discrepancy at the received sectors, propagates it over bearing and time to all others, and states "obstacle" or "clear"
only where an episode-level test keeps the error below a level that the user sets.

![Overview of CSEP](docs/framework.png)

## Quick start

```
pip install -r requirements.txt
python examples/quickstart.py      # the whole receiver on synthetic data, about one minute, CPU, no PyTorch
python paper/tables.py             # Tables 2, 4 and A1 of the paper and further results, a few seconds
python paper/figures.py            # Figures 3-6
pytest                             # properties of the method: causality, no use of unsent or hidden sonar, ...
```

## Use the receiver on your own data

The receiver needs three arrays per episode: the range of the first sonar return, and the camera's predicted log range
and "no return" logit, each of shape (episodes, 128 frames, sectors).

```python
from csep.episodes import Episodes
from csep.receivers import TREES, Session
from csep.risk import calibrate, uncertainty
from csep.trees import fit_trees, predict_trees

session = Session(Episodes(dataset, range_m, log_range, free_logit, site), "unsent", sectors_per_packet=8)
session.missing            # which claims the received sonar leaves open
session.fields["full"]     # the range field: pi, eta, mu, sigma for every frame, sector and threshold
```

`dataset` is a `csep.config.Dataset` with the number of sectors, the range thresholds and the bearings of the sonar.
[examples/quickstart.py](examples/quickstart.py) shows cross-fitting, calibration and the decision.

## Reproduce the paper

There are three entry points, depending on how far back you want to start.

**1. From the results** (seconds). `results/` holds the certified claims and errors of every receiver and episode.
`paper/tables.py` also prints results that the paper does not tabulate: all receivers on SOVIS, differences with 95%
intervals, and results by range threshold, site, payload and packet loss.

**2. From the episodes** (some hours on a desktop computer with a GPU). `episodes/` holds the camera predictions and
the first sonar returns of all episodes, 30 MB in total.

```
python scripts/run_all.py --episodes episodes --runs runs                      # 36 configurations
python scripts/summarize.py --runs runs --out results/summary.npz
python scripts/leave_one_session_out.py --dataset Eilat --episodes episodes --runs runs
python scripts/leave_one_session_out.py --dataset SOVIS --episodes episodes --runs runs
```

[docs/reproducibility.md](docs/reproducibility.md) says how closely a rerun matches `results/` and how long it takes.

**3. From the raw data** (about 75 GB and some GPU hours). See [docs/data.md](docs/data.md).

## Layout

| Path | Content | Paper |
| --- | --- | --- |
| `csep/config.py` | all constants | Table 1 |
| `csep/episodes.py` | episodes, camera prior | 3.1, 3.3 |
| `csep/evidence.py` | sonar link, blind zone, event field | 3.1, 3.4 |
| `csep/range_field.py` | Gaussian process with the camera as its mean | 3.4 |
| `csep/trees.py`, `csep/network.py` | the two learners | 3.5 |
| `csep/risk.py` | episode-level test | 3.6 |
| `csep/receivers.py` | CSEP, baselines and ablations | 3.7 |
| `csep/camera.py` | camera network | 3.3 |
| `data/` | raw recordings to episodes | Appendix A |
| `scripts/` | training, runs, summary, recorded packet losses | 4 |
| `paper/` | tables and figures | 4 |

The method constants were fixed on the calibration sessions. Variants that were tried but
not used, such as sector selection at the sender or one model for all cases, are not part of this repository.

## Licences

| Part | Licence |
| --- | --- |
| Code | MIT, see [LICENSE](LICENSE) |
| `episodes/Eilat_*.npz`, camera images in `results/examples.npz` and in the figures | CC BY 4.0, derived from the [Eilat dataset](https://doi.org/10.5281/zenodo.12093143) |
| `episodes/SOVIS_*.npz` | CC BY-SA 4.0, derived from the [SOVIS dataset](https://huggingface.co/datasets/weitung1121/SOVIS) |

Changes to the original data: camera images were turned into network predictions, sonar frames into the range of the
first return per bearing sector, and example images were resized. Raw data, the ASUNA link file and the weights of
Depth Anything V2 are not included; [docs/data.md](docs/data.md) says where to get them.

## Citation

See [CITATION.cff](CITATION.cff). Please also cite the datasets that you use.
