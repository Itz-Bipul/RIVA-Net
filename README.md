# RIVA-Net research code and data

This repository supports **Context-based cervical-cell classification under annotation ambiguity: a retrospective evaluation of RIVA-Net**.

The main analysis uses saved predictions to reproduce the manuscript results. It does not train models, fit calibration parameters or calculate new explanations. Separate scripts are provided for optional inference with the fitted checkpoints.

![RIVA-Net architecture](results/figures/main/Figure_2_preview.png)

## Study summary

| Item | Details |
|---|---|
| Dataset | RIVA conventional Pap smear images |
| Local reconstruction | 26,158 annotation marks and 16,211 candidate cells |
| Evaluation reference | 14,866 cells with a unique modal label; 1,345 ties excluded |
| Groups | 111 groups based on filenames; patient identity is unverified |
| Classes | NILM, ENDO, INFL, ASC-US, LSIL, ASC-H, HSIL, SCC |
| Evaluation | Five stored outer folds and seeds 42, 123 and 2026 |
| Benchmark | 13 pipelines, 12 model families and 180 fitted models |
| Final RIVA-Net | Macro-F1 0.386; accuracy 0.527 |
| Comparison with PVTv2-B2 | Macro-F1 difference 0.0179; 95% interval -0.0024 to 0.0418; Holm p = 0.274 |

RIVA-Net and RIVA-Net-plain use the same fitted weights. Their comparison measures changes in inference, rather than the effect of removing the context gate. The difference from PVTv2-B2 is inconclusive. See the [study limitations](docs/RESEARCH_LIMITATIONS.md).

## Notebooks

- [Manuscript results](notebooks/01_Reproduce_Manuscript_Results.ipynb): saved tables, statistical checks and nine numerical figures.
- [Saved explanations](notebooks/02_Review_Saved_XAI.ipynb): results for 16 selected cells and two explanation panels.

Both notebooks include executed outputs. The saved results can be inspected without running the cells. The [13 archived notebooks](archive/notebooks/) also include their original outputs and execution counts.

## Run the analysis

Use Python 3.11 or later. The original analysis used Python 3.12; this package was also tested with Python 3.11. Run these commands from the repository root:

```bash
python -m venv .venv
# Activate the environment before installing packages.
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

On Windows, activate the environment with `.venv\Scripts\Activate.ps1`. On Linux or macOS, use `source .venv/bin/activate`.

To use Jupyter notebooks, also install `requirements-notebooks.txt`. The two notebooks in `notebooks/` cover the same analysis and the review of saved explanation maps. New files are written to `outputs/`. This analysis does not need a GPU, the full image dataset or model checkpoints. It runs offline after the dependencies are installed.

## Repository contents

| Folder | Contents |
|---|---|
| `src/rivanet_repro/` | Metrics, statistical analysis, plotting, the RIVA-Net model and optional inference |
| `scripts/` | Analysis, validation, download and upload scripts |
| `notebooks/` | Result reproduction and review of the 16 saved explanation cases |
| `data/metadata/` | Local cell and annotation manifests, image inventory and stored splits |
| `data/predictions/` | Out-of-fold and calibrated probabilities for 13 pipelines and four inference settings |
| `data/inputs/` | Compressed original inputs, including predictions for each seed and training histories |
| `data/xai/`, `data/crops/` | Saved attribution arrays and 32 paired input crops for 16 cells |
| `results/` | Original analysis tables, manuscript figures and editable tables |
| `archive/` | Earlier analysis code and 13 notebooks with their original saved outputs |
| `literature/` | References and literature comparison tables |
| `config/` | Study settings, input mappings and the checkpoint catalog |
| `provenance/` | File hashes, software records and validation reports |

The 16,211 local candidates have not been mapped to the 15,949 canonical cells reported in the dataset paper. A unique modal label is not an independently adjudicated diagnosis, and 77.3% of retained cells have one annotation. Original metadata contain paths from the earlier research computer. The analysis tools use image IDs and paths within this repository.

Line ending conversion is disabled in `.gitattributes` to preserve the original file hashes across operating systems. After editing a source file or metadata, run `python scripts/refresh_manifest.py`.

## Images and model checkpoints

The original images are available from the [RIVA data record](https://doi.org/10.5281/zenodo.17288879) under CC BY-NC 4.0:

```bash
python scripts/download_data.py --extract
python scripts/verify_images.py --images-root data/raw
```

The 180 fitted checkpoints are separate GitHub Release assets, listed in `config/checkpoint_manifest.json`. Together they occupy about 58.99 GB. Each file represents one fold and one seed. RIVA-Net uses 15 checkpoints; RIVA-Net-plain uses those same files.

After the release is uploaded and the repository URL is configured, optional RIVA-Net inference can be run as follows. Install `requirements-inference.txt` first, with a PyTorch build suited to your machine.

```bash
python scripts/fetch_checkpoints.py --model RIVA-Net
python scripts/verify_package.py --assets-dir checkpoints --model RIVA-Net
python scripts/infer_cell.py --cell-id cell_0000927 --images-root data/raw --assets-dir checkpoints
```

CPU predictions use FP32 and may differ slightly from the original CUDA AMP outputs. See [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for inference settings and the earlier GPU analysis.

## License and citation

Original code is available under the [MIT license](LICENSE). Dataset material, derived images and the contributors' fine-tuning contributions have separate terms. Pretrained components retain their upstream licenses. See [THIRD_PARTY_NOTICES.md](docs/THIRD_PARTY_NOTICES.md).

Cite the [RIVA dataset paper](https://doi.org/10.1038/s41597-025-06280-2), the [data record](https://doi.org/10.5281/zenodo.17288879) and the version of this research release used. Author details in `CITATION.cff` remain **[need to complete]**.

## Upload instructions

Publish the contents of `repository/` as the Git repository. Attach the files in `release_assets/` to release `v1.0.0`. Keep the outer package, checkpoint files and repository ZIP outside Git history. See [UPLOADING.md](docs/UPLOADING.md).

The proposed [Data and Code Availability statement](docs/DATA_AND_CODE_AVAILABILITY.txt) retains a placeholder for the repository URL. Use it after the repository and release assets are public. The [validation report](provenance/VALIDATION.md) lists the checks completed locally.
