# Reproducing the results

## Analysis of saved predictions

Install `requirements-analysis.txt` and follow the commands in the repository README. `reproduce_results.py` calculates the classification metrics, confidence intervals, paired comparisons, calibration scores, uncertainty measures, referral counts, fold and seed results, influence estimates and AUCs from the saved explanation curves.

Use **10,000 resamples and seed 20261204** to reproduce the manuscript intervals and paired test results. A smaller number of resamples is useful for checking the setup but will give different interval estimates. The bootstrap samples the 111 filename groups and conditions on the fitted predictions. No calibration parameters are fitted.

`validate_reproduction.py` compares 15 numerical tables with the original results. The explanation maps are read from the saved arrays. Plotting them does not calculate new attributions.

## Local reference reconstruction

`scripts/reconstruct_reference.py` applies the original greedy clustering procedure with a 20 pixel distance threshold to the annotation manifest. It checks each candidate's annotation membership, centroid and modal label against the stored manifest. This verifies the local procedure; it does not map those candidates to the canonical MeanShift cells or provide an independent diagnostic reference.

The stored fold assignments are reused. Regenerating them with another software version could change the evaluation partitions.

## Optional checkpoint inference

Install `requirements-inference.txt` with a PyTorch build suited to the machine. Download the original RIVA images and obtain the required checkpoints from the [shared Google Drive folder](https://drive.google.com/drive/folders/1ihmK4oOqCX0NmfHrkA1JMUL9gfOKG6BI). Import them with `scripts/fetch_checkpoints.py --source-dir PATH`. `infer_cell.py` finds the test fold from the cell's filename group. Its modes are:

- `full`: three seeds, eight test time transformations and prior adjustment within each seed.
- `plain`: the mean of three seed probabilities without augmentation or prior adjustment.
- `plain-seed`: one specified seed without augmentation or prior adjustment.

The `--temperature` option applies the saved temperature for the corresponding ensemble. It is unavailable for a single seed.

The model is created with `pretrained=False` and loaded from the fitted checkpoint. No training or pretrained download takes place. Verify the checkpoint hashes before loading them. CUDA uses the original float16 autocast policy; CPU uses FP32, so probabilities may differ slightly.

## Earlier GPU and explanation analysis

The source in `archive/analysis/` contains the functions used by the original 36 cell analysis notebook. It includes Integrated Gradients for 16 selected cells, LayerCAM controls and repeated measurements of inference time. Running it requires CUDA, the 15 RIVA-Net checkpoints, the original image patches and the recorded dependencies.

```bash
python scripts/prepare_workspace.py --workspace outputs/legacy_workspace --assets-dir checkpoints --images-root data/raw
python scripts/run_archived_analysis.py --workspace outputs/legacy_workspace --with-inference
```

The setup script restores the original input files and checks their hashes. It copies the RIVA-Net source notebook, extracts the model class and does not execute its training cells. Results are written inside the selected workspace.

The 13 notebooks in `archive/notebooks/` record earlier data preparation and model development. Their original saved outputs and execution counts are included. These outputs were restored from the recorded source copies without running the notebooks. A check prevents accidental execution; the original local paths require adaptation before use.

## Software records

Use the requirements files for installation. `environment/recorded_full_snapshot.txt` records an earlier environment; `provenance/recorded_analysis_environment.json` records the final original analysis. The separate CPU environment used to check this package is recorded in `environment/tested_cpu_environment.json` and `environment/tested_cpu_requirements.txt`.

The exact runtime overrides for every training run and immutable revisions of the original pretrained weights were not fully recorded. Reproducing the saved results does not resolve these gaps or the [study limitations](RESEARCH_LIMITATIONS.md).
