# RIVA-Net

Code, saved results and fitted models for cervical cell classification with RIVA-Net.

[![Analysis checks](https://github.com/Itz-Bipul/RIVA-Net/actions/workflows/reproduce.yml/badge.svg)](https://github.com/Itz-Bipul/RIVA-Net/actions/workflows/reproduce.yml)

![RIVA-Net architecture](results/figures/main/Figure_2_preview.png)

## Start here

- [Results notebook](notebooks/01_Reproduce_Manuscript_Results.ipynb): benchmark tables, statistical comparisons and nine numerical figures.
- [Explanation notebook](notebooks/02_Review_Saved_XAI.ipynb): summaries for 16 selected cells and two explanation panels.
- [Original notebooks](archive/notebooks/): data preparation and model development, with their original saved outputs.
- [Model downloads](https://github.com/Itz-Bipul/RIVA-Net/releases/tag/v1.0.0): 180 fitted checkpoints and checksums.

The notebooks include saved tables and figures. The main analysis uses stored probabilities and requires no training, model inference, calibration fitting or new attribution calculation.

## Study data

| Item | Details |
|---|---|
| Dataset | RIVA conventional Pap smear images |
| Local reference construction | 26,158 annotation marks and 16,211 candidate cells |
| Evaluation reference | 14,866 cells with a unique modal label; 1,345 ties excluded |
| Groups | 111 groups based on filenames; patient identity is unverified |
| Classes | NILM, ENDO, INFL, ASC-US, LSIL, ASC-H, HSIL, SCC |
| Evaluation | Five stored outer folds; seeds 42, 123 and 2026 |
| Benchmark | 13 pipelines, 12 model families and 180 fitted models |
| Final RIVA-Net | Macro-F1 0.386; accuracy 0.527 |
| Comparison with PVTv2-B2 | Macro-F1 difference 0.0179; 95% interval -0.0024 to 0.0418; Holm p = 0.274 |

RIVA-Net and RIVA-Net-plain share fitted weights. Their comparison concerns inference settings. The difference from PVTv2-B2 is inconclusive. The local candidates have not been mapped to the dataset's 15,949 canonical cells. See [study limitations](docs/RESEARCH_LIMITATIONS.md).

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
python scripts/render_tables.py
```

For Jupyter, also install `requirements-notebooks.txt`. New outputs are written to `outputs/`. The analysis runs offline after installation and does not need a GPU, the full image dataset or model checkpoints. The original analysis used Python 3.12; the package has also been checked with Python 3.11. GitHub Actions runs the analysis with Python 3.12.

## Images and model inference

The original images and annotations are available from the [RIVA data record](https://doi.org/10.5281/zenodo.17288879) under CC BY-NC 4.0:

```bash
python scripts/download_data.py --extract
python scripts/verify_images.py --images-root data/raw
```

Checkpoints are distributed through [release v1.0.0](https://github.com/Itz-Bipul/RIVA-Net/releases/tag/v1.0.0). The 180 files total 58.99 GB and are listed in `config/checkpoint_manifest.json`. Each file represents one fold and one seed. RIVA-Net needs 15 files; the plain setting uses the same weights. You can download only the files you need.

For optional RIVA-Net inference, install `requirements-inference.txt` with a PyTorch build suited to your machine, then run:

```bash
python scripts/fetch_checkpoints.py --model RIVA-Net
python scripts/verify_package.py --assets-dir checkpoints --model RIVA-Net
python scripts/infer_cell.py --cell-id cell_0000927 --images-root data/raw --assets-dir checkpoints
```

CPU inference uses FP32 and may differ slightly from the recorded CUDA AMP outputs. The inference script does not train a model. See [reproduction details](docs/REPRODUCIBILITY.md) for all settings.

## Files

| Folder | Contents |
|---|---|
| `src/rivanet_repro/` | Analysis, metrics, plotting, model definition and optional inference |
| `scripts/` | Reproduction, validation and download tools |
| `notebooks/` | Executed analysis and explanation notebooks |
| `archive/` | Original model development notebooks and earlier analysis code |
| `data/` | Reference manifests, splits, saved probabilities, calibration parameters, attribution arrays and input crops |
| `results/` | Numerical results, figures and editable tables |
| `config/` | Study settings, input mappings and checkpoint catalog |
| `provenance/` | File hashes and validation records |
| `environment/` | Tested and recorded software versions |

The stored folds and source data hashes are preserved. Line ending conversion is disabled to keep file hashes stable across operating systems. After an intentional file edit, run `python scripts/refresh_manifest.py` before verification.

## Citation and licenses

Software maintainer: [Bipul Chandra Das](https://github.com/Itz-Bipul). Use [CITATION.cff](CITATION.cff) to cite this software version. Cite the [RIVA dataset paper](https://doi.org/10.1038/s41597-025-06280-2) and [data record](https://doi.org/10.5281/zenodo.17288879) when using the source data.

Original code uses the [MIT license](LICENSE). Dataset material and the contributors' original fine-tuning contributions have separate terms. Pretrained components retain their upstream licenses. See [third party notices](docs/THIRD_PARTY_NOTICES.md) and [model terms](LICENSES/WEIGHTS_NOTICE.txt).
