# Local release validation

The package was validated without training, calibration fitting, model inference or new attribution calculation.

| Check | Result |
|---|---|
| Fixed-probability reproduction | 88 checks passed across all 13 pipelines |
| Comparison with original tables | 15 regenerated tables matched; maximum absolute difference below 1e-14 |
| Group bootstrap and paired tests | Original 10,000 draws, seed 20261204; intervals and Holm results reproduced |
| Inference variants | All four reconstructed from stored seed probabilities and original prior strengths |
| Local reference reconstruction | All 16,211 candidates, memberships, centroids and modal targets matched; 1,345 ties |
| Source images | All 959 patch SHA-256 values matched the original image inventory |
| Fitted checkpoints | All 180 files independently read back and SHA-256 matched after staging (58.99 GB) |
| Shared RIVA-Net checkpoints | All 15 files and five supporting files downloaded without sign-in; every SHA-256 matched the original upload folder |
| Numerical tests | Seven unit tests passed |
| Citation metadata | CITATION.cff validates against the official CFF schema; author placeholder retained |
| Notebooks | Both notebooks executed without errors; tables and all 11 numerical figures are saved in the notebook files |
| Archived notebook outputs | Original outputs and execution counts restored for all 13 notebooks; source hashes and code matched; no notebooks rerun |
| Packaging | Python wheel built successfully |
| Figure generation | All 11 numerical plots regenerated from saved records and displayed in the executed notebooks |

The tested CPU environment is recorded in `environment/tested_cpu_environment.json`. Checkpoint hashes establish byte integrity, not new per-model predictive validation. The optional fresh GPU inference/XAI replay was not rerun during packaging. GitHub Actions has passed the full analysis on Python 3.12. Clinical and reference-identity limitations remain in `docs/RESEARCH_LIMITATIONS.md`.
