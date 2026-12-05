# RIVA-Net

Code, saved predictions and reproducible analyses for cervical cell classification with RIVA-Net.

[![Analysis checks](https://github.com/Itz-Bipul/RIVA-Net/actions/workflows/reproduce.yml/badge.svg)](https://github.com/Itz-Bipul/RIVA-Net/actions/workflows/reproduce.yml)

## Notebooks

- [Results notebook](notebooks/01_Reproduce_Manuscript_Results.ipynb): benchmark results, statistical comparisons and saved plots.
- [Explanation notebook](notebooks/02_Review_Saved_XAI.ipynb): summaries and attribution maps for 16 selected cells.
- [Original notebooks](archive/notebooks/): data preparation and model development with the original saved outputs.

All 15 notebooks contain saved outputs. The main analysis uses stored probabilities and requires no training, model inference, calibration fitting or new attribution calculation.

## Study data

| Item | Details |
|---|---|
| Dataset | RIVA conventional Pap smear images |
| Local reconstruction | 26,158 annotation marks and 16,211 candidate cells |
| Evaluation reference | 14,866 cells with a unique modal label; 1,345 ties excluded |
| Groups | 111 groups based on filenames; patient identity is unverified |
| Classes | NILM, ENDO, INFL, ASC-US, LSIL, ASC-H, HSIL, SCC |
| Evaluation | Five stored outer folds; seeds 42, 123 and 2026 |
| Benchmark | 13 pipelines, 12 model families and 180 fitted models |
| Final RIVA-Net | Macro-F1 0.386; accuracy 0.527 |
| Comparison with PVTv2-B2 | Macro-F1 difference 0.0179; 95% interval -0.0024 to 0.0418; Holm p = 0.274 |

RIVA-Net and RIVA-Net-plain share fitted weights. Their comparison concerns inference settings. The difference from PVTv2-B2 is inconclusive. The local candidates have not been mapped to the dataset's 15,949 canonical cells. See [study limitations](docs/RESEARCH_LIMITATIONS.md) and [model protocols](config/model_protocols.json).

## Reproduce the results

Use Python 3.11 or later. Create and activate an environment, then run these commands from the repository root:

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

For Jupyter, also install `requirements-notebooks.txt`. New files are written to `outputs/`. The analysis runs offline after installation and does not need a GPU, the full image dataset or model checkpoints. GitHub Actions runs the analysis with Python 3.12; the package has also been tested with Python 3.11.

## Original images

The original images and annotations are available from the [RIVA data record](https://doi.org/10.5281/zenodo.17288879) under CC BY-NC 4.0:

```bash
python scripts/download_data.py --extract
python scripts/verify_images.py --images-root data/raw
```

## Model checkpoints

[Download the 15 RIVA-Net checkpoints (1.72 GB) from Google Drive](https://drive.google.com/drive/folders/1ihmK4oOqCX0NmfHrkA1JMUL9gfOKG6BI). The set covers five stored outer folds and three seeds. The full and plain settings use the same weights, and the seed 42 files support the selected explanation cases. The [shared checkpoint manifest](config/shared_checkpoint_manifest.json) lists the 15 files, individual download links and SHA-256 hashes. All files were downloaded anonymously and matched the original hashes.

The [complete checkpoint catalog](config/checkpoint_manifest.json) records all 180 benchmark fits for provenance. Baseline checkpoint files are not included in the shared set. Their recorded comparison metrics can be reproduced from the saved probabilities without loading their weights.

After downloading the required files, import them from a local folder:

```bash
python scripts/fetch_checkpoints.py --source-dir /path/to/downloaded/checkpoints --model RIVA-Net
python scripts/verify_package.py --assets-dir checkpoints --model RIVA-Net
```

For optional RIVA-Net inference, install `requirements-inference.txt` with a PyTorch build suited to your machine, then run:

```bash
python scripts/infer_cell.py --cell-id cell_0000927 --images-root data/raw --assets-dir checkpoints
```

CPU inference uses FP32 and may differ slightly from the recorded CUDA AMP outputs. The inference script does not train a model. See [reproduction details](docs/REPRODUCIBILITY.md) for all settings.

## Files

| Folder | Contents |
|---|---|
| `src/rivanet_repro/` | Analysis, metrics, plotting, model definition and optional inference |
| `scripts/` | Reproduction, validation and data import tools |
| `notebooks/` | Executed analysis and explanation notebooks |
| `archive/` | Original model development notebooks and earlier analysis code |
| `data/` | Reference manifests, splits, probabilities, calibration parameters, attribution arrays and input crops |
| `results/analysis_tables/` | Numerical results used to check the reproduced analysis |
| `config/` | Study settings, model protocols and checkpoint catalog |
| `provenance/` | File hashes and validation records |
| `environment/` | Tested and recorded software versions |

The stored folds and source data hashes are preserved. Line ending conversion is disabled to keep file hashes stable across operating systems. After an intentional file edit, run `python scripts/refresh_manifest.py` before verification.

## Citation and licenses

Software maintainer: [Bipul Chandra Das](https://github.com/Itz-Bipul). Use [CITATION.cff](CITATION.cff) to cite this software version. Cite the [RIVA dataset paper](https://doi.org/10.1038/s41597-025-06280-2) and [data record](https://doi.org/10.5281/zenodo.17288879) when using the source data.

Original code uses the [MIT license](LICENSE). Dataset material and the contributors' original fine-tuning contributions have separate terms. Pretrained components retain their upstream licenses. See [third party notices](docs/THIRD_PARTY_NOTICES.md) and [model terms](LICENSES/WEIGHTS_NOTICE.txt).
