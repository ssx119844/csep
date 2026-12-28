# Episode files

Camera predictions and first sonar returns of all episodes; see [docs/data.md](../docs/data.md) for the arrays.

* `Eilat_*.npz`: CC BY 4.0. Derived from Treibitz et al., *ROV-based multi-sensor dataset: Synchronized camera and
  sonar images taken in the tropical waters of the Red Sea, Eilat*, Zenodo 2024,
  <https://doi.org/10.5281/zenodo.12093143>.
* `SOVIS_*.npz`: CC BY-SA 4.0. Derived from Chen et al., *SOVIS: A Sonar-Visual Dataset for Cross-Modal Underwater
  Robot Perception*, <https://huggingface.co/datasets/weitung1121/SOVIS>.

Changes: camera images were turned into network predictions, and sonar frames into the range of the first return per
bearing sector.
