# %% [markdown]
# ## 15. Group intervals for probability quality and calibration
# Proper-score and fixed-bin ECE intervals resample the same filename groups used for the classification analysis. They condition on the already selected temperatures and model predictions.

# %%
probability_intervals = []
group_sizes = np.bincount(GIX, minlength=G)
boot_n = WEIGHTS @ group_sizes
for model in MODELS:
    for stage, p in [("before", P[model]), ("after", CAL[model])]:
        loss = -np.log(np.clip(p[np.arange(len(Y)), Y], 1e-15, 1))
        brier = ((p - np.eye(K)[Y]) ** 2).sum(1)
        values = {
            "nll": (WEIGHTS @ np.bincount(GIX, weights=loss, minlength=G)) / boot_n,
            "brier": (WEIGHTS @ np.bincount(GIX, weights=brier, minlength=G)) / boot_n,
        }
        confidence = p.max(1)
        bins = np.minimum((confidence * 15).astype(int), 14)
        signed = np.zeros((G, 15))
        np.add.at(signed, (GIX, bins), (p.argmax(1) == Y).astype(float) - confidence)
        values["ece"] = abs(WEIGHTS @ signed).sum(1) / boot_n
        for name, v in values.items():
            probability_intervals.append(
                {
                    "model": model,
                    "stage": stage,
                    "metric": name,
                    "low": np.quantile(v, 0.025),
                    "high": np.quantile(v, 0.975),
                    "draws": BOOT_DRAWS,
                    "unit": "filename group; selected fitted pipeline and saved calibration fixed",
                }
            )
export(probability_intervals, "probability_quality_group_intervals.csv")
status(
    "Probability-quality intervals",
    "completed",
    "NLL, multiclass Brier and fixed-bin ECE group intervals before/after existing calibration for all models.",
)

# %% [markdown]
# ## 16. Evidence boundaries, release registry and final report
# This notebook completes the supported saved-output analyses and the declared checkpoint/XAI scope. It cannot resolve physical cell identities or patient mappings, create matched training experiments, or invent external cases, expert ratings, concepts or masks. Completion is not a declaration of journal readiness.

# %%
limits = [
    {
        "topic": "Physical cell reconstruction",
        "state": "unresolved prerequisite",
        "evidence": "16,211 local candidates versus 15,949 published cells; greedy clustering differs from the published construction. Requires canonical mapping or independent validation.",
    },
    {
        "topic": "Biological independence",
        "state": "unverified patient identities",
        "evidence": "111 stored filename groups; patient/slide/specimen fields empty. Stored-group disjointness passed; patient independence is not established.",
    },
    {
        "topic": "Independent reference standard",
        "state": "not available",
        "evidence": "Most retained references have one annotation, and ties are excluded. Tie inference reports observed-vote compatibility only.",
    },
    {
        "topic": "Matched architectural training controls",
        "state": "not performed, per user instruction",
        "evidence": "No training, fine-tuning, optimizer updates or calibrator fitting. Inference-only ablations share existing models and do not isolate the context architecture.",
    },
    {
        "topic": "External testing",
        "state": "not available",
        "evidence": "No verified independent external dataset/inference protocol supplied; existing external summary is blocked.",
    },
    {
        "topic": "Expert/reader validation",
        "state": "not available",
        "evidence": "No genuine blinded ratings or independent expert concepts/masks supplied; no reader-benefit or expert-localization claim.",
    },
    {
        "topic": "XAI scope",
        "state": "bounded exploratory evaluation",
        "evidence": f"{len(case_summaries)} selected unique cases, not a population sample. IG convergence is explicitly flagged. Explains plain matching-fold seed-42 float32 logits, not full final-ensemble decisions.",
    },
    {
        "topic": "Robustness",
        "state": "exploratory saved subset",
        "evidence": "64 class-stratified cells with repeated perturbations; label preservation unverified. Does not establish scanner/site robustness or causal shortcuts.",
    },
    {
        "topic": "Calibration and study selection",
        "state": "retrospective development",
        "evidence": "Saved temperatures and model choices reuse development data. Group resampling is conditional on fitted predictions and omits training/model-selection uncertainty.",
    },
]
limitations = export(limits, "evidence_boundaries.csv", 12)
export(CORE_CHECKS, "verification_checks.csv")
save_json("provenance/input_sha256.json", INPUTS)
save_json("provenance/checkpoint_sha256.json", CHECKPOINTS)
save_json(
    "provenance/final_environment.json",
    {
        **environment,
        "elapsed_seconds": time.time() - START,
        "no_training": True,
        "input_gradient_explanation_only": True,
        "all_core_checks_passed": all(x["passed"] for x in CORE_CHECKS),
    },
)
case_summary = pd.DataFrame(case_summaries)
xai_table = pd.DataFrame(xai_rows)
if len(xai_table):
    xai_table["deletion_advantage"] = (
        xai_table.random_deletion_auc - xai_table.deletion_auc
    )
    xai_table["insertion_advantage"] = (
        xai_table.insertion_auc - xai_table.random_insertion_auc
    )
    descriptive = (
        xai_table.groupby("branch")
        .agg(
            branch_rows=("cell_id", "size"),
            unique_cases=("cell_id", "nunique"),
            median_deletion_advantage=("deletion_advantage", "median"),
            median_insertion_advantage=("insertion_advantage", "median"),
            median_noise_correlation=("layercam_noise_correlation", "median"),
            median_randomized_head_correlation=(
                "layercam_randomized_head_correlation",
                "median",
            ),
        )
        .reset_index()
    )
    export(descriptive, "xai_descriptive_summary.csv", 2)
    print(
        "XAI complete unique cases:",
        len(case_summary),
        "converged:",
        int(case_summary.ig_converged.sum()),
    )
status(
    "Release",
    "completed",
    "Analysis-only notebook executed; original research artifacts preserved; source/input/checkpoint provenance and limitations exported.",
)
save_json(
    "execution_summary.json",
    {
        "status": "completed analysis-only release",
        "model_training": False,
        "calibrator_fitting": False,
        "models": len(MODELS),
        "raw_prediction_rows_checked": sum(r["rows"] for r in prediction_checks),
        "core_checks": len(CORE_CHECKS),
        "all_core_checks_passed": all(x["passed"] for x in CORE_CHECKS),
        "group_bootstrap_draws": BOOT_DRAWS,
        "xai_unique_cases": len(case_summary),
        "xai_groups": selection.group_id.nunique(),
        "xai_ig_converged_cases": int(case_summary.ig_converged.sum()),
        "xai_branch_rows": len(xai_table),
        "tie_inference_cells": len(tie_rows),
        "elapsed_seconds": time.time() - START,
        "sections": STATUS,
        "limitations": limits,
    },
)

import html


def section_table(filename, title, rows=25):
    f = pd.read_csv(OUT / "tables" / filename)
    return (
        "<section><h2>"
        + html.escape(title)
        + "</h2>"
        + f.head(rows).to_html(index=False, float_format=lambda v: f"{v:.5f}", border=0)
        + '<p><a href="tables/'
        + filename
        + '">Complete CSV ('
        + str(len(f))
        + " rows)</a></p></section>"
    )


parts = [
    "<h1>RIVA analysis</h1><p>Executed 4 December 2026 from the G:/Riva archive. All weights and saved temperatures are reused. Original research files are preserved. Inference and explanation evaluation are retrospective; the study limitations are recorded below.</p>"
]
parts.append(
    "<p><strong>Verified:</strong> "
    + f'{len(MODELS)} benchmark entries; {sum(r["rows"] for r in prediction_checks):,} raw prediction rows; {len(CORE_CHECKS):,} checks passed; {len(case_summary)} XAI cases; {int(case_summary.ig_converged.sum())} met both IG convergence criteria; {len(tie_rows):,} excluded ties evaluated descriptively.'
    + "</p>"
)
for filename, title, rows in [
    ("benchmark_metrics.csv", "All saved benchmark pipelines", 13),
    ("paired_benchmark_inference.csv", "Conditional paired group inference", 12),
    (
        "inference_only_ablation_metrics.csv",
        "TTA and prior adjustment isolated without training",
        4,
    ),
    (
        "inference_only_ablation_inference.csv",
        "Conditional inference-enhancement comparisons",
        3,
    ),
    ("per_class_metrics.csv", "Per-class performance", 8),
    ("calibration_summary.csv", "Calibration with saved temperatures", 26),
    ("uncertainty_error_detection.csv", "Uncertainty ranks errors", 39),
    ("measured_inference_efficiency.csv", "Measured complete inference cost", 2),
    ("xai_case_summary.csv", "XAI numerical convergence by unique case", 20),
    (
        "checkpoint_prediction_reproduction.csv",
        "Fresh checkpoint reproduction and recovered TTA verification",
        20,
    ),
    ("evidence_boundaries.csv", "Unresolved evidence and claim boundaries", 12),
]:
    if filename == "per_class_metrics.csv":
        f = pd.read_csv(OUT / "tables" / filename)
        parts.append(
            "<section><h2>RIVA-Net per-class performance</h2>"
            + f[f.model.eq("RIVA-Net")].to_html(
                index=False, float_format=lambda v: f"{v:.5f}", border=0
            )
            + "</section>"
        )
    else:
        parts.append(section_table(filename, title, rows))
parts.append("<section><h2>Analysis figures</h2>")
for path in sorted((OUT / "figures").glob("*.png")):
    if not path.name.startswith("xai_"):
        parts.append(
            "<h3>"
            + html.escape(path.stem.replace("_", " "))
            + '</h3><img src="figures/'
            + path.name
            + '" alt="'
            + html.escape(path.stem)
            + '">'
        )
parts.append(
    "</section><section><h2>Bounded explanation gallery</h2><p>Explanation maps describe the single-seed plain EMA function. Cases with IG convergence failure remain flagged. Raw arrays and per-case provenance are available in the xai folder.</p>"
)
for path in sorted((OUT / "figures").glob("xai_*.png")):
    parts.append(
        '<img src="figures/' + path.name + '" alt="' + html.escape(path.stem) + '">'
    )
parts.append("</section><section><h2>Complete output index</h2><ul>")
for path in sorted((OUT / "tables").glob("*")):
    parts.append(
        '<li><a href="tables/' + path.name + '">' + html.escape(path.name) + "</a></li>"
    )
parts.append(
    '</ul><p><a href="execution_summary.json">Execution summary</a> · <a href="provenance/input_sha256.json">Input hashes</a> · <a href="provenance/checkpoint_sha256.json">Checkpoint hashes</a></p></section>'
)
css = "body{font:15px/1.6 system-ui,Segoe UI,sans-serif;color:#223447;background:#edf2f5;margin:0}main{max-width:1200px;margin:auto;padding:35px;background:white}h1,h2{color:#153b4e}section{padding:20px 0;border-bottom:1px solid #dae4e8;overflow:auto}table{border-collapse:collapse;font-size:12px;width:100%}th,td{padding:8px;border-bottom:1px solid #dce5eb;text-align:left}th{background:#edf4f6}img{width:100%;height:auto;margin:16px 0}a{color:#176b80}@media print{main{padding:5px}img{break-inside:avoid}}"
(OUT / "RIVA_Complete_Analysis_Report.html").write_text(
    '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RIVA analysis without training</title><style>'
    + css
    + "</style></head><body><main>"
    + "".join(parts)
    + "</main></body></html>",
    encoding="utf-8",
)
files = []
for path in sorted(OUT.rglob("*")):
    if path.is_file() and path.name not in ["artifact_manifest.json"]:
        files.append(
            {
                "path": path.relative_to(OUT).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha(path),
            }
        )
save_json("artifact_manifest.json", files)
display(Markdown("**Completed:** " + str(OUT / "RIVA_Complete_Analysis_Report.html")))
