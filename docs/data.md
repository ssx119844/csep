# From raw data to episodes

| Dataset | Source | Licence | Size used |
| --- | --- | --- | --- |
| Eilat | <https://doi.org/10.5281/zenodo.12093143> | CC BY 4.0 | four of the five sessions |
| SOVIS | <https://huggingface.co/datasets/weitung1121/SOVIS> | CC BY-SA 4.0 (data), MIT (its tools) | all frames below 2 m depth |
| ASUNA, Werbellin lake | <https://sites.google.com/marsci.haifa.ac.il/asuna> | ask its authors | link states only, `berlin.mat` |
| Depth Anything V2 Small | `depth-anything/Depth-Anything-V2-Small-hf` on Hugging Face | Apache-2.0 | encoder, downloaded on first use |

The fifth Eilat session, `20221211_092506`, is not used: its sonar images have a different size, and their range scale
could not be verified.

## Eilat

Unpack the sessions into one folder, so that it holds `20221211_133252/samples.json`, `.../sonar/`, `.../camera/`, etc.

```
python data/prepare_eilat.py --raw <Eilat folder> --out work/eilat
for each fold in 0 1 2 deploy and each seed in 0 1 2:
    python scripts/train_camera.py --dataset Eilat --fold <fold> --seed <seed> --labels work/eilat --out work/camera
python data/make_episodes.py --dataset Eilat --labels work/eilat --camera work/camera --out episodes
```

## SOVIS

```
python data/prepare_sovis.py profiles --raw <SOVIS folder> --out work/sovis
python data/prepare_sovis.py labels   --raw <SOVIS folder> --out work/sovis
python data/prepare_sovis.py images   --raw <SOVIS folder> --out work/sovis
for each fold in 0 1 2 deploy and each seed in 0 1 2:
    python scripts/train_camera.py --dataset SOVIS --fold <fold> --seed <seed> --labels work/sovis --out work/camera
python data/make_episodes.py --dataset SOVIS --labels work/sovis --camera work/camera --out episodes
```

## ASUNA link states

```
python data/prepare_links.py --mat berlin.mat --out work/links.npz
python scripts/recorded_loss.py --episodes episodes --links work/links.npz --out results/recorded_loss.json
```

## Episode files

`episodes/<dataset>_<seed>.npz`, one per seed of the camera network, with parts j = 0, 1, 2 (calibration folds, camera
predictions out of fold) and j = 3 (test sites):

| Array | Shape | Content |
| --- | --- | --- |
| `range_j` | episodes, 128, sectors | range of the first sonar return in metres, `inf` without a return |
| `log_range_j` | episodes, 128, sectors | camera: predicted log range |
| `free_logit_j` | episodes, 128, sectors | camera: logit of "no return within range" |
| `site_j` | episodes | session (Eilat: E1-E4) or site (SOVIS: A, C-F) |
