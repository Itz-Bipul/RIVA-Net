"""Reconstruct all four inference configurations from saved seed vectors; no models."""

from pathlib import Path
import sys
import json
import argparse
import pandas as pd
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from rivanet_repro.metrics import probabilities, softmax
from rivanet_repro.analysis import ensemble

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=REPO / "outputs/inference_variant_verification.json",
    )
    args = parser.parse_args()
    index = {
        x["workspace_path"]: x
        for x in json.loads((REPO / "config/legacy_input_manifest.json").read_text())[
            "files"
        ]
    }
    prefix = "04_Training_Outputs/checkpoint_recovery_v1/predictions/"
    final = pd.read_csv(
        REPO / index[prefix + "RIVA-Net_test_predictions.csv"]["repo_path"]
    )
    plain = pd.read_csv(
        REPO / index[prefix + "RIVA-Net-plain_test_predictions.csv"]["repo_path"]
    )
    params = json.loads((REPO / "data/calibration/prior_parameters.json").read_text())
    original_final = probabilities(final)
    original_plain = probabilities(plain)
    tta = np.zeros_like(original_final)
    prior_plain = np.zeros_like(original_plain)
    for (fold, seed), indices in final.groupby(["fold", "seed"]).groups.items():
        info = params[f"{fold}:{seed}"]
        tta[indices] = softmax(
            np.log(np.clip(original_final[indices], 1e-300, 1))
            + info["tau"] * np.log(info["training_prior"])
        )
    for (fold, seed), indices in plain.groupby(["fold", "seed"]).groups.items():
        info = params[f"{fold}:{seed}"]
        prior_plain[indices] = softmax(
            np.log(np.clip(original_plain[indices], 1e-12, 1))
            - info["tau"] * np.log(info["training_prior"])
        )

    def with_p(frame, p):
        f = frame.copy()
        f["probabilities"] = [json.dumps(x.tolist()) for x in p]
        return f

    variants = {
        "plain": plain,
        "tta_only": with_p(final, tta),
        "prior_only_saved_tau": with_p(plain, prior_plain),
        "tta_plus_prior": final,
    }
    checks = []
    for name, raw in variants.items():
        saved = pd.read_csv(
            REPO / "data/predictions" / f"inference_ablation_{name}.csv.gz"
        ).sort_values("cell_id")
        reconstructed = (
            ensemble(raw).set_index("cell_id").loc[saved.cell_id].reset_index()
        )
        error = float(abs(probabilities(reconstructed) - probabilities(saved)).max())
        checks.append(
            dict(
                variant=name,
                max_absolute_probability_difference=error,
                passed=error < 1e-12,
            )
        )
        if error >= 1e-12:
            raise AssertionError(name)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(
            dict(
                passed=True,
                checks=checks,
                training=False,
                inference=False,
                calibrator_fitting=False,
                policy="Stored TTA-selected strengths reused for prior-only; not retuned.",
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        "PASS: all four inference variants reconstructed from stored seed probabilities"
    )
