# Software environments

Use `requirements-analysis.txt` for the CPU analysis. `tested_cpu_requirements.txt` lists the package versions used to check this release. The accompanying JSON records the operating system and Python version.

`recorded_full_snapshot.txt` records an earlier research environment. It is not a minimal installation file or evidence that every training run used the same environment. The final original analysis environment is recorded in `provenance/recorded_analysis_environment.json`.

The original GPU analysis used PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128 and timm 1.0.29. Install a PyTorch build suited to the target machine for optional inference. Exact pretrained revisions and all runtime changes during training were not recorded; Table S11 identifies these gaps.
