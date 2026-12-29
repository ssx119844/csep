# What to expect when you rerun the code

`results/` holds the numbers behind Tables 2, 4 and A1 of the paper and behind the further tables of
`paper/tables.py`.

* **Trees** are deterministic for a fixed version of scikit-learn (1.7.2 here).
* **Networks** gave identical predictions when retrained on the same computer (PyTorch 2.10, CUDA 12.8; checked for
  seed 0 on SOVIS and in the Eilat blind zone). Another GPU or
  another version of PyTorch will change them slightly.
* **Camera networks** cannot be reproduced exactly: seed 0 on Eilat was trained without a fixed random seed. The files in
  `episodes/` hold the predictions that all later steps use.

| Step | Time on a desktop computer (24 threads, 8 GB GPU) |
| --- | --- |
| trees of one configuration | 2 to 10 min with three jobs side by side, about 2 GB of memory each |
| networks of one configuration | 1 min (SOVIS), 6 min (Eilat) |
| all 36 configurations | about 3 h |
| one camera network | 10 to 25 min |

`scripts/run_all.py` runs two tree jobs side by side by default; use `--tree-jobs 1` with less than 16 GB of memory.
