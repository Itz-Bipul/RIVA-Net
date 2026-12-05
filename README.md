# RIVA-Net

Code, data and notebooks for cervical cell classification with RIVA-Net.

[![Analysis checks](https://github.com/Itz-Bipul/RIVA-Net/actions/workflows/reproduce.yml/badge.svg)](https://github.com/Itz-Bipul/RIVA-Net/actions/workflows/reproduce.yml)

## Notebooks

- [Results](notebooks/01_Reproduce_Manuscript_Results.ipynb): saved analysis tables and plots.
- [Explanations](notebooks/02_Review_Saved_XAI.ipynb): saved attribution maps and case summaries.
- [Original notebooks](archive/notebooks/): data preparation and model development with saved outputs.

## Installation and analysis

Use Python 3.11 or later. From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# Linux or macOS: source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python -m pip install -e . --no-deps
python scripts/verify_package.py
python scripts/reconstruct_reference.py
python scripts/verify_inference_order.py
python scripts/reproduce_results.py --draws 10000
python scripts/validate_reproduction.py
python scripts/reproduce_figures.py --analysis-dir outputs/reproduced
```

For Jupyter, also install `requirements-notebooks.txt`. The default analysis uses saved predictions and requires no training or checkpoint files. New files are written to `outputs/`. See [reproduction instructions](docs/REPRODUCIBILITY.md) for the optional workflows.

## Data

The original RIVA images and annotations are available from the [dataset record](https://doi.org/10.5281/zenodo.17288879).

```bash
python scripts/download_data.py --extract
python scripts/verify_images.py --images-root data/raw
```

The supplied manifests, splits and probability files are described in [data documentation](docs/DATA_PROVENANCE.md). Model and training settings are in [model protocols](config/model_protocols.json).

## Model checkpoints

[Download the 15 RIVA-Net checkpoints (1.72 GB)](https://drive.google.com/drive/folders/1ihmK4oOqCX0NmfHrkA1JMUL9gfOKG6BI). These cover five stored folds and seeds 42, 123 and 2026. Full and plain RIVA-Net use the same weights.

The [shared checkpoint manifest](config/shared_checkpoint_manifest.json) contains the file links and SHA-256 hashes. After downloading the files:

```bash
python scripts/fetch_checkpoints.py --source-dir /path/to/downloaded/checkpoints --model RIVA-Net
python scripts/verify_package.py --assets-dir checkpoints --model RIVA-Net
```

For optional inference, install `requirements-inference.txt` with a PyTorch build suited to your machine:

```bash
python scripts/infer_cell.py --cell-id cell_0000927 --images-root data/raw --assets-dir checkpoints
```

The complete benchmark catalog is retained in `config/checkpoint_manifest.json`. The shared model files contain RIVA-Net only; baseline results can be reproduced from the supplied probabilities.

## Files

| Folder | Contents |
|---|---|
| `notebooks/`, `archive/` | Analysis and original model notebooks |
| `src/rivanet_repro/`, `scripts/` | Model, analysis and reproduction code |
| `data/` | Reference manifests, splits, probabilities and saved attribution inputs |
| `results/analysis_tables/` | Numerical reference results |
| `config/` | Study settings, protocols and checkpoint catalogs |
| `environment/`, `provenance/` | Software versions, checksums and validation records |

After editing a file, run `python scripts/refresh_manifest.py` to update the integrity manifest.

## Citation and licenses

Use [CITATION.cff](CITATION.cff) to cite the software. Cite the [RIVA dataset paper](https://doi.org/10.1038/s41597-025-06280-2) and [data record](https://doi.org/10.5281/zenodo.17288879) when using the source data.

Original code uses [MIT](LICENSE). Source data, derived material and model checkpoints have separate terms. See [third party notices](docs/THIRD_PARTY_NOTICES.md) and [model terms](LICENSES/WEIGHTS_NOTICE.txt).
