"""Compare recalculated tables with the original analysis results."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=REPO / "outputs/reproduced")
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    source = REPO / "results/analysis_tables"
    checks = []
    tests = [
        (
            "benchmark_metrics.csv",
            ["model"],
            [
                "accuracy",
                "macro_f1",
                "macro_recall",
                "macro_auroc",
                "macro_ap",
                "nll",
                "brier",
                "ece",
            ],
        ),
        (
            "per_class_metrics.csv",
            ["model", "class"],
            ["n", "correct", "recall", "precision", "f1"],
        ),
        (
            "paired_benchmark_inference.csv",
            ["reference", "control"],
            ["difference", "ci_low", "ci_high", "group_swap_p", "holm_p"],
        ),
        (
            "inference_only_ablation_metrics.csv",
            ["variant"],
            [
                "accuracy",
                "macro_f1",
                "macro_recall",
                "macro_auroc",
                "macro_ap",
                "nll",
                "brier",
                "ece",
            ],
        ),
        (
            "inference_only_ablation_inference.csv",
            ["reference", "control"],
            ["difference", "ci_low", "ci_high", "group_swap_p", "holm_p"],
        ),
        ("calibration_summary.csv", ["model", "stage"], ["nll", "brier", "ece"]),
        (
            "probability_quality_group_intervals.csv",
            ["model", "stage", "metric"],
            ["low", "high"],
        ),
        (
            "uncertainty_error_detection.csv",
            ["model", "method"],
            [
                "error_auroc",
                "error_ap",
                "error_prevalence",
                "expert_entropy_spearman_multiply_annotated",
            ],
        ),
        ("risk_coverage_summary.csv", ["model", "method"], ["aurc", "excess_aurc"]),
        (
            "seed_metrics.csv",
            ["model", "seed"],
            [
                "accuracy",
                "macro_f1",
                "macro_recall",
                "macro_auroc",
                "macro_ap",
                "nll",
                "brier",
                "ece",
            ],
        ),
        (
            "fold_metrics.csv",
            ["model", "fold"],
            [
                "accuracy",
                "macro_f1",
                "macro_recall",
                "macro_auroc",
                "macro_ap",
                "nll",
                "brier",
                "ece",
            ],
        ),
        (
            "validation_selected_operating_points.csv",
            ["model", "method", "fold"],
            [
                "validation_threshold",
                "test_n",
                "accepted_n",
                "coverage",
                "accepted_accuracy",
            ],
        ),
        (
            "selective_per_class.csv",
            ["model", "method", "fold", "class"],
            [
                "n",
                "accepted",
                "accepted_correct_exact",
                "coverage",
                "exact_recall_among_accepted",
            ],
        ),
        ("group_metric_intervals.csv", ["model", "metric"], ["low", "high"]),
        ("group_class_intervals.csv", ["model", "class", "metric"], ["low", "high"]),
    ]
    for filename, keys, columns in tests:
        new = pd.read_csv(a.output / filename).set_index(keys)
        old = pd.read_csv(source / filename).set_index(keys).loc[new.index]
        x = new[columns].to_numpy(float)
        y = old[columns].to_numpy(float)
        err = float(np.nanmax(abs(x - y)))
        passed = bool(np.allclose(x, y, atol=1e-9, rtol=1e-10, equal_nan=True))
        checks.append(
            dict(
                file=filename,
                rows=len(new),
                columns=len(columns),
                max_absolute_difference=err,
                passed=passed,
            )
        )
        print(("PASS" if passed else "FAIL"), filename, "max difference", err)
    report = dict(
        passed=all(r["passed"] for r in checks),
        tables=len(checks),
        checks=checks,
        no_training=True,
        no_model_inference=True,
        note="Exact archived intervals require the full 10,000 draws and recorded seed; reduced-draw CI smoke checks are not equivalent.",
    )
    target = a.report or a.output / "archived_value_comparison.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(1)
