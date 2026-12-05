# RIVA-Net v1.0.0

This release shares the code and saved results for the retrospective RIVA-Net study.

- Two executed analysis notebooks and 13 original notebooks with saved outputs.
- Reference manifests, stored folds, probabilities, calibration parameters and training histories.
- Saved attribution arrays and paired input crops for 16 selected cells.
- Model definitions, protocol records, checkpoint catalog and validation tools.

The [15 RIVA-Net checkpoints (1.72 GB)](https://drive.google.com/drive/folders/1ihmK4oOqCX0NmfHrkA1JMUL9gfOKG6BI) are available through Google Drive. They cover five folds and three seeds and support both the full and plain settings. Anonymous downloads of every file matched the original SHA-256 hashes. Baseline binaries are not included. The `CHECKPOINT_SHA256SUMS.txt` release asset records the complete historical benchmark catalog; the shared 15-file set is listed in `config/shared_checkpoint_manifest.json`. The default analysis uses saved predictions and requires no checkpoint download or new training.

Original images and annotations remain available from https://doi.org/10.5281/zenodo.17288879. Original code uses MIT; source data, derived material and model checkpoints have separate terms documented in the repository.
