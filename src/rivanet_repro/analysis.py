"""CPU-only reconstruction of manuscript statistics from fixed probabilities.

No torch import, model call, optimizer, fitting or network operation occurs here.
The archived tables remain immutable; new outputs go to an explicit directory.
"""

from pathlib import Path
import json
import gzip
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score
from .metrics import (
    CLASSES,
    SEEDS,
    probabilities,
    softmax,
    entropy,
    metrics,
    calibration,
    f1_from_confusion,
    holm,
    uncertainty,
    risk_curve,
)


def ensemble(raw):
    p = probabilities(raw)
    numbers = pd.DataFrame(p, columns=range(8))
    numbers["cell_id"] = raw.cell_id.to_numpy()
    mean = numbers.groupby("cell_id")[list(range(8))].mean()
    result = (
        raw.drop_duplicates("cell_id")
        .set_index("cell_id")
        .loc[mean.index]
        .reset_index()
    )
    result["probabilities"] = [json.dumps(x.tolist()) for x in mean.to_numpy()]
    return result


def reproduce_all(repo, output, draws=10000):
    repo = Path(repo).resolve()
    output = Path(output).resolve()
    if (
        output == repo
        or output.is_relative_to(repo / "data")
        or output.is_relative_to(repo / "results")
    ):
        raise ValueError("Choose a new output directory, not frozen data or results")
    output.mkdir(parents=True, exist_ok=True)
    checks = []

    def check(name, condition, detail=None):
        checks.append(dict(check=name, passed=bool(condition), detail=detail))
        if not condition:
            raise AssertionError(name + ": " + str(detail))

    def save(name, rows):
        f = pd.DataFrame(rows)
        f.to_csv(output / name, index=False)
        return f

    original = repo / "results/analysis_tables"
    spec = json.loads((repo / "config/study.json").read_text())
    index = json.loads((repo / "config/legacy_input_manifest.json").read_text())[
        "files"
    ]
    lookup = {x["workspace_path"]: x for x in index}

    def archived(path):
        return pd.read_csv(repo / lookup[path]["repo_path"])

    def raw_path(model, role):
        prefix = (
            "04_Training_Outputs/checkpoint_recovery_v1"
            if model in ["RIVA-Net", "RIVA-Net-plain", "MaxViT-T"]
            else "Dataset/outputs/separated_runs/separated_v1"
        )
        return prefix + "/predictions/" + model + "_" + role + "_predictions.csv"

    files = sorted((repo / "data/predictions").glob("*_oof.csv.gz"))
    models = [p.name.removesuffix("_oof.csv.gz") for p in files]
    check("13 pipeline labels", len(models) == 13)
    reference = pd.read_csv(repo / "data/metadata/cell_manifest.csv").set_index(
        "cell_id"
    )
    partitions = pd.read_csv(repo / "data/metadata/cv_splits.csv")
    for fold in range(5):
        roles = {
            r: set(g.group_id)
            for r, g in partitions[partitions.outer_fold.eq(fold)].groupby("role")
        }
        check(
            f"fold {fold}: separated stored groups",
            not (
                roles["train"] & roles["validation"]
                or roles["train"] & roles["test"]
                or roles["validation"] & roles["test"]
            ),
        )
    frames = {
        m: pd.read_csv(repo / "data/predictions" / f"{m}_oof.csv.gz")
        .sort_values("cell_id")
        .reset_index(drop=True)
        for m in models
    }
    base = frames["RIVA-Net"]
    ids = base.cell_id
    Y = base.reference_target.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    check(
        "14866 references / 111 stored filename groups",
        len(base) == 14866 and base.group_id.nunique() == 111,
    )
    groups = sorted(base.group_id.unique())
    gix = base.group_id.map({g: i for i, g in enumerate(groups)}).to_numpy()
    G = len(groups)
    rng = np.random.default_rng(spec["bootstrap_seed"])
    weights = rng.multinomial(G, np.ones(G) / G, size=draws)
    swaps = rng.integers(0, 2, size=(draws, G))
    cms = {}
    bf1 = {}
    scores = []
    intervals = []
    classes = []
    class_intervals = []
    probs = {}
    raw_test = {}
    raw_val = {}
    calibrated = {}
    seed_scores = []
    fold_scores = []
    temperatures = pd.read_csv(repo / "data/calibration/temperatures.csv")
    calibration_rows = []
    operating = []
    selective = []
    uqrows = []
    riskrows = []
    prob_intervals = []
    boot_n = weights @ np.bincount(gix, minlength=G)
    expected = pd.read_csv(original / "benchmark_metrics.csv").set_index("model")
    for model in models:
        f = frames[model]
        p = probabilities(f)
        probs[model] = p
        check(
            model + ": aligned cell identity",
            np.array_equal(f.cell_id, ids) and not f.cell_id.duplicated().any(),
        )
        check(
            model + ": local reference and filename group",
            np.array_equal(f.reference_target, reference.loc[ids].majority_label)
            and np.array_equal(f.group_id, reference.loc[ids].group_id),
        )
        check(
            model + ": argmax labels",
            np.array_equal(f.prediction, np.array(CLASSES)[p.argmax(1)]),
        )
        row = dict(model=model, groups=G, **metrics(Y, p))
        scores.append(row)
        error = max(
            abs(row[k] - float(expected.loc[model, k]))
            for k in [
                "accuracy",
                "macro_f1",
                "macro_recall",
                "macro_auroc",
                "macro_ap",
                "ece",
                "nll",
                "brier",
            ]
        )
        check(
            model + ": all archived benchmark metrics reproduced", error < 1e-9, error
        )
        cm = np.zeros((G, 8, 8), int)
        np.add.at(cm, (gix, Y, p.argmax(1)), 1)
        cms[model] = cm
        pooled = cm.sum(0)
        boots = np.einsum("bg,gij->bij", weights, cm)
        bf1[model] = f1_from_confusion(boots)
        tp = np.diagonal(boots, axis1=-2, axis2=-1)
        rec = np.divide(
            tp,
            boots.sum(2),
            out=np.full_like(tp, np.nan, dtype=float),
            where=boots.sum(2) > 0,
        )
        intervals.append(
            dict(
                model=model,
                metric="macro_f1",
                low=np.quantile(bf1[model], 0.025),
                high=np.quantile(bf1[model], 0.975),
                draws=draws,
            )
        )
        for j, c in enumerate(CLASSES):
            n = pooled[j].sum()
            pred = pooled[:, j].sum()
            correct = pooled[j, j]
            classes.append(
                dict(
                    model=model,
                    **{"class": c},
                    n=n,
                    correct=correct,
                    groups=f.loc[Y == j, "group_id"].nunique(),
                    recall=correct / n,
                    precision=correct / pred if pred else 0,
                    f1=2 * correct / (n + pred) if n + pred else 0,
                )
            )
            class_intervals.append(
                dict(
                    model=model,
                    **{"class": c},
                    metric="recall",
                    low=np.nanquantile(rec[:, j], 0.025),
                    high=np.nanquantile(rec[:, j], 0.975),
                )
            )
        raw = archived(raw_path(model, "test"))
        rv = archived(raw_path(model, "validation"))
        raw_test[model] = raw
        raw_val[model] = rv
        check(
            model + ": test fold/seed coverage",
            set(zip(raw.fold, raw.seed)) == {(f, s) for f in range(5) for s in SEEDS},
        )
        check(
            model + ": mean of three seed probabilities",
            np.allclose(
                probabilities(
                    ensemble(raw).set_index("cell_id").loc[ids].reset_index()
                ),
                p,
                atol=1e-12,
            ),
        )
        for seed, g in raw.groupby("seed"):
            seed_scores.append(
                dict(
                    model=model,
                    seed=seed,
                    **metrics(
                        g.reference_target.map(
                            {c: i for i, c in enumerate(CLASSES)}
                        ).to_numpy(),
                        probabilities(g),
                    ),
                )
            )
        for fold, g in f.groupby("fold"):
            fold_scores.append(
                dict(
                    model=model,
                    fold=fold,
                    **metrics(
                        g.reference_target.map(
                            {c: i for i, c in enumerate(CLASSES)}
                        ).to_numpy(),
                        probabilities(g),
                    ),
                )
            )
        q = np.zeros_like(p)
        for temp in temperatures[temperatures.model.eq(model)].itertuples():
            mask = f.fold.eq(temp.fold).to_numpy()
            q[mask] = softmax(np.log(np.clip(p[mask], 1e-15, 1)) / temp.temperature)
        calibrated[model] = q
        for stage, arr in [("before", p), ("after", q)]:
            calibration_rows.append(
                dict(model=model, stage=stage, **calibration(Y, arr))
            )
            loss = -np.log(np.clip(arr[np.arange(len(Y)), Y], 1e-15, 1))
            br = ((arr - np.eye(8)[Y]) ** 2).sum(1)
            conf = arr.max(1)
            bins = np.minimum((conf * 15).astype(int), 14)
            signed = np.zeros((G, 15))
            np.add.at(signed, (gix, bins), (arr.argmax(1) == Y).astype(float) - conf)
            values = dict(
                nll=(weights @ np.bincount(gix, weights=loss, minlength=G)) / boot_n,
                brier=(weights @ np.bincount(gix, weights=br, minlength=G)) / boot_n,
                ece=abs(weights @ signed).sum(1) / boot_n,
            )
            for metric, value in values.items():
                prob_intervals.append(
                    dict(
                        model=model,
                        stage=stage,
                        metric=metric,
                        low=np.quantile(value, 0.025),
                        high=np.quantile(value, 0.975),
                        draws=draws,
                    )
                )
        u = uncertainty(raw, f)
        errors = p.argmax(1) != Y
        multiple = reference.loc[ids].num_annotators.gt(1).to_numpy()
        rho = spearmanr(
            f.expert_entropy.to_numpy()[multiple], u["entropy"][multiple]
        ).statistic
        for method, value in u.items():
            uqrows.append(
                dict(
                    model=model,
                    method=method,
                    error_auroc=roc_auc_score(errors, value),
                    error_ap=average_precision_score(errors, value),
                    error_prevalence=errors.mean(),
                    expert_entropy_spearman_multiply_annotated=rho,
                )
            )
            coverage, risk, threshold, aurc, excess = risk_curve(errors, value)
            save(
                f"risk_coverage_{model}_{method}.csv",
                dict(coverage=coverage, risk=risk, threshold=threshold),
            )
            riskrows.append(
                dict(model=model, method=method, aurc=aurc, excess_aurc=excess)
            )
        for fold in range(5):
            vraw = rv[rv.fold.eq(fold)]
            v = ensemble(vraw)
            vu = uncertainty(vraw, v)
            mask = f.fold.eq(fold).to_numpy()
            pt = p[mask]
            yt = Y[mask]
            for method in u:
                threshold = float(np.quantile(vu[method], 0.8, method="higher"))
                keep = u[method][mask] <= threshold
                operating.append(
                    dict(
                        model=model,
                        method=method,
                        fold=fold,
                        validation_threshold=threshold,
                        test_n=len(yt),
                        accepted_n=int(keep.sum()),
                        coverage=float(keep.mean()),
                        accepted_accuracy=(
                            float((pt.argmax(1)[keep] == yt[keep]).mean())
                            if keep.any()
                            else np.nan
                        ),
                    )
                )
                for j, c in enumerate(CLASSES):
                    m = yt == j
                    accepted = m & keep
                    a = int(accepted.sum())
                    n = int(m.sum())
                    correct = int((accepted & (pt.argmax(1) == j)).sum())
                    selective.append(
                        dict(
                            model=model,
                            method=method,
                            fold=fold,
                            **{"class": c},
                            n=n,
                            accepted=a,
                            accepted_correct_exact=correct,
                            coverage=a / n if n else np.nan,
                            exact_recall_among_accepted=correct / a if a else np.nan,
                        )
                    )
        print("Reproduced", model, flush=True)
    paired = []

    def paired_row(ref, control, a, b, ba, bb):
        observed = float(f1_from_confusion(a.sum(0)) - f1_from_confusion(b.sum(0)))
        bd = ba - bb
        first = np.einsum("bg,gij->bij", swaps, a - b) + b.sum(0)
        second = a.sum(0) + b.sum(0) - first
        null = f1_from_confusion(first) - f1_from_confusion(second)
        return dict(
            reference=ref,
            control=control,
            difference=observed,
            ci_low=np.quantile(bd, 0.025),
            ci_high=np.quantile(bd, 0.975),
            group_swap_p=(1 + np.sum(abs(null) >= abs(observed) - 1e-14)) / (draws + 1),
            draws=draws,
        )

    for model in models:
        if model != "RIVA-Net":
            paired.append(
                paired_row(
                    "RIVA-Net",
                    model,
                    cms["RIVA-Net"],
                    cms[model],
                    bf1["RIVA-Net"],
                    bf1[model],
                )
            )
    adjusted = holm([r["group_swap_p"] for r in paired])
    for r, v in zip(paired, adjusted):
        r["holm_p"] = v
    variants = {}
    variant_boot = {}
    variant_cm = {}
    variant_scores = []
    variant_pairs = []
    for name in ["plain", "tta_only", "prior_only_saved_tau", "tta_plus_prior"]:
        v = (
            pd.read_csv(repo / "data/predictions" / f"inference_ablation_{name}.csv.gz")
            .set_index("cell_id")
            .loc[ids]
            .reset_index()
        )
        arr = probabilities(v)
        variants[name] = arr
        variant_scores.append(dict(variant=name, **metrics(Y, arr)))
        cm = np.zeros((G, 8, 8), int)
        np.add.at(cm, (gix, Y, arr.argmax(1)), 1)
        variant_cm[name] = cm
        variant_boot[name] = f1_from_confusion(np.einsum("bg,gij->bij", weights, cm))
    for name in ["tta_only", "prior_only_saved_tau", "tta_plus_prior"]:
        variant_pairs.append(
            paired_row(
                name,
                "plain",
                variant_cm[name],
                variant_cm["plain"],
                variant_boot[name],
                variant_boot["plain"],
            )
        )
    adjusted = holm([r["group_swap_p"] for r in variant_pairs])
    for r, v in zip(variant_pairs, adjusted):
        r["holm_p"] = v
    # Marginal temperature-score point estimates must match their frozen records.
    caldf = pd.DataFrame(calibration_rows).set_index(["model", "stage"])
    calref = pd.read_csv(original / "calibration_summary.csv").set_index(
        ["model", "stage"]
    )
    check(
        "All saved-temperature probability scores reproduced",
        float(
            abs(caldf[["ece", "nll", "brier"]] - calref[["ece", "nll", "brier"]])
            .max()
            .max()
        )
        < 1e-9,
    )
    sel = pd.DataFrame(selective)
    selref = pd.read_csv(original / "selective_per_class.csv").set_index(
        ["model", "method", "fold", "class"]
    )
    selnew = sel.set_index(["model", "method", "fold", "class"])
    check(
        "All referral accepted/correct counts reproduced",
        np.array_equal(
            selnew.loc[selref.index, ["n", "accepted", "accepted_correct_exact"]],
            selref[["n", "accepted", "accepted_correct_exact"]],
        ),
    )
    influence = []
    for unit, values in [("fold", range(5)), ("group_id", groups)]:
        for value in values:
            keep = (base[unit] != value).to_numpy()
            influence.append(
                dict(
                    unit=unit,
                    omitted=value,
                    difference=metrics(Y[keep], probs["RIVA-Net"][keep])["macro_f1"]
                    - metrics(Y[keep], probs["PVTv2-B2"][keep])["macro_f1"],
                )
            )
    outputs = {
        "benchmark_metrics.csv": scores,
        "group_metric_intervals.csv": intervals,
        "per_class_metrics.csv": classes,
        "group_class_intervals.csv": class_intervals,
        "paired_benchmark_inference.csv": paired,
        "inference_only_ablation_metrics.csv": variant_scores,
        "inference_only_ablation_inference.csv": variant_pairs,
        "calibration_summary.csv": calibration_rows,
        "probability_quality_group_intervals.csv": prob_intervals,
        "uncertainty_error_detection.csv": uqrows,
        "validation_selected_operating_points.csv": operating,
        "selective_per_class.csv": selective,
        "risk_coverage_summary.csv": riskrows,
        "seed_metrics.csv": seed_scores,
        "fold_metrics.csv": fold_scores,
        "influence.csv": influence,
    }
    for name, rows in outputs.items():
        save(name, rows)
    # Recompute recorded perturbation AUC advantages directly from saved arrays.
    xrows = []
    for src in sorted((repo / "data/xai").glob("*_raw_attributions.npz")):
        arrays = np.load(src, allow_pickle=False)
        cell = src.name.removesuffix("_raw_attributions.npz")
        for branch in [0, 1]:
            x = arrays[f"fractions_{branch}"]
            trap = getattr(np, "trapezoid", np.trapz if hasattr(np, "trapz") else None)
            deletion = float(
                trap(arrays[f"random_deletion_{branch}"], x)
                - trap(arrays[f"deletion_{branch}"], x)
            )
            insertion = float(
                trap(arrays[f"insertion_{branch}"], x)
                - trap(arrays[f"random_insertion_{branch}"], x)
            )
            xrows.append(
                dict(
                    cell_id=cell,
                    branch=branch,
                    deletion_advantage=deletion,
                    insertion_advantage=insertion,
                )
            )
    xf = save("saved_xai_auc_recheck.csv", xrows)
    xr = pd.read_csv(original / "quantitative_xai.csv").set_index(["cell_id", "branch"])
    xn = xf.set_index(["cell_id", "branch"])
    check(
        "32 saved XAI branch AUC advantages reproduced",
        len(xrows) == 32
        and np.allclose(
            xn.loc[xr.index, "deletion_advantage"],
            xr.random_deletion_auc - xr.deletion_auc,
            atol=1e-9,
        )
        and np.allclose(
            xn.loc[xr.index, "insertion_advantage"],
            xr.insertion_auc - xr.random_insertion_auc,
            atol=1e-9,
        ),
    )
    result = dict(
        passed=all(x["passed"] for x in checks),
        checks=checks,
        bootstrap_draws=draws,
        bootstrap_seed=spec["bootstrap_seed"],
        model_training=False,
        calibrator_fitting=False,
        model_inference=False,
        numerical_xai_recalculation=False,
        note="XAI AUCs were recomputed from stored perturbation curves; attribution functions were not re-evaluated. Filename-group intervals condition on fitted predictions.",
    )
    (output / "verification.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result
