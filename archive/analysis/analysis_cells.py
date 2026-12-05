# %% [markdown]
# # Complete RIVA analysis: saved models only
# This notebook performs no model training, fine-tuning, or calibrator fitting. It reads the frozen G:/Riva archive and writes a new dated analysis release. Original notebooks, predictions and checkpoints are preserved.
# The statistical unit is the stored filename-derived slide group, not a verified patient. All inference is retrospective and conditional on fitted predictions. Missing independent references, external data and genuine expert ratings remain explicit limitations.

# %%
from pathlib import Path
from collections import Counter
import os
import sys
import json
import hashlib
import time
import platform
import ast
import gc
import warnings
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import scipy
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    cohen_kappa_score,
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image as DisplayImage
from PIL import Image, ImageOps

ROOT = Path(os.environ.get("RIVA_PROJECT_ROOT", "G:/Riva")).resolve()
OUT = ROOT / "27_Final_Analysis_No_Training_20261204"
OUT.mkdir(parents=True, exist_ok=True)
for name in [
    "tables",
    "figures",
    "corrected_predictions",
    "xai",
    "provenance",
    "progress",
]:
    (OUT / name).mkdir(exist_ok=True)
CLASSES = ["NILM", "ENDO", "INFL", "ASC-US", "LSIL", "ASC-H", "HSIL", "SCC"]
K = 8
CI = {c: i for i, c in enumerate(CLASSES)}
SEEDS = [42, 123, 2026]
RNG_SEED = 20261204
BOOT_DRAWS = 10000
RUN_XAI = True
XAI_CASES_PER_CLASS = 2
RUN_TIE_INFERENCE = True
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
    }
)
INPUTS = {}
STATUS = []
CORE_CHECKS = []
START = time.time()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def json_default(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return str(x)


def save_json(name, obj):
    p = OUT / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(obj, indent=2, default=json_default, ensure_ascii=False),
        encoding="utf-8",
    )
    return p


def read_csv(path, **kwargs):
    path = Path(path)
    INPUTS[path.relative_to(ROOT).as_posix()] = sha(path)
    return pd.read_csv(path, **kwargs)


def export(frame, name, preview=8):
    frame = pd.DataFrame(frame)
    p = OUT / "tables" / name
    frame.to_csv(p, index=False)
    print(f"{name}: {len(frame):,} rows")
    display(frame.head(preview))
    return frame


def figure(fig, name):
    for ext in ["png", "svg"]:
        fig.savefig(OUT / "figures" / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    display(DisplayImage(filename=str(OUT / "figures" / f"{name}.png")))
    plt.close(fig)


def status(section, state, detail):
    STATUS.append({"section": section, "status": state, "detail": detail})
    save_json("progress/sections.json", STATUS)


def check(condition, label):
    CORE_CHECKS.append({"check": label, "passed": bool(condition)})
    assert condition, label


def prob(frame):
    p = np.stack(frame.probabilities.map(json.loads)).astype(float)
    assert (
        p.shape == (len(frame), K)
        and np.isfinite(p).all()
        and (p >= 0).all()
        and np.max(abs(p.sum(1) - 1)) < 2e-5
    )
    return p / p.sum(1, keepdims=True)


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-15, 1))).sum(-1)


def derive(frame, p):
    f = frame.copy()
    p = p / p.sum(1, keepdims=True)
    f["probabilities"] = [json.dumps(a.tolist()) for a in p]
    f["prediction"] = np.array(CLASSES)[p.argmax(1)]
    f["confidence"] = p.max(1)
    f["predictive_entropy"] = entropy(p)
    return f


def ensemble(frame):
    cols = list(range(K))
    a = pd.DataFrame(prob(frame), columns=cols)
    a["cell_id"] = frame.cell_id.to_numpy()
    means = a.groupby("cell_id")[cols].mean()
    meta = (
        frame.drop_duplicates("cell_id")
        .set_index("cell_id")
        .loc[means.index]
        .reset_index()
    )
    assert frame.groupby("cell_id").fold.nunique().eq(1).all()
    return derive(meta, means.to_numpy())


def f1cm(cm):
    den = cm.sum(-1) + cm.sum(-2)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    return np.divide(
        2 * tp, den, out=np.zeros_like(den, dtype=float), where=den > 0
    ).mean(-1)


def calibration(p, y, bins=15):
    conf = p.max(1)
    correct = p.argmax(1) == y
    assignment = np.minimum((conf * bins).astype(int), bins - 1)
    n = np.bincount(assignment, minlength=bins)
    cs = np.bincount(assignment, weights=conf, minlength=bins)
    ok = np.bincount(assignment, weights=correct, minlength=bins)
    ece = np.sum(abs(ok - cs)) / len(y)
    return {
        "ece": float(ece),
        "nll": float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean()),
        "brier": float(((p - np.eye(K)[y]) ** 2).sum(1).mean()),
    }


def metrics(y, p):
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=range(K))
    auroc = [
        roc_auc_score(y == i, p[:, i]) if 0 < (y == i).sum() < len(y) else np.nan
        for i in range(K)
    ]
    ap = [
        average_precision_score(y == i, p[:, i]) if (y == i).any() else np.nan
        for i in range(K)
    ]
    return {
        "n": len(y),
        "accuracy": float((y == pred).mean()),
        "macro_f1": float(f1cm(cm)),
        "macro_recall": float(
            np.divide(
                np.diag(cm), cm.sum(1), out=np.zeros(K), where=cm.sum(1) > 0
            ).mean()
        ),
        "macro_auroc": float(np.mean(auroc)),
        "macro_ap": float(np.mean(ap)),
        **calibration(p, y),
    }


def holm(values):
    p = np.asarray(values)
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    )
    return out


CFG = json.loads(
    (ROOT / "02_Configuration/research_config.json").read_text(encoding="utf-8")
)
environment = {
    "python": sys.version,
    "executable": sys.executable,
    "platform": platform.platform(),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "scipy": scipy.__version__,
    "root": str(ROOT),
    "output": str(OUT),
    "seed": RNG_SEED,
    "bootstrap_draws": BOOT_DRAWS,
    "model_training": False,
    "calibrator_fitting": False,
    "created_utc": datetime.now(timezone.utc).isoformat(),
}
save_json("provenance/environment.json", environment)
print(
    "Project:",
    ROOT,
    "\nOutput:",
    OUT,
    "\nModel training: DISABLED; saved temperatures reused without fitting.",
)

# %% [markdown]
# ## 1. Data, reference labels and stored-group independence
# Internal annotation consistency does not validate physical cell clustering. The reference is a unique modal annotation; single annotations and excluded ties are reported separately. No patient-disjoint claim is made.

# %%
cells = read_csv(ROOT / "Dataset/outputs/manifests/cell_manifest.csv")
raw = read_csv(ROOT / "Dataset/outputs/manifests/raw_annotation_manifest.csv")
splits = read_csv(ROOT / "Dataset/outputs/splits/cv_splits.csv")
check(cells.cell_id.is_unique, "unique cell identifiers")
for filename, key in [
    ("Dataset/outputs/manifests/cell_manifest.csv", "manifest_sha256"),
    (
        "Dataset/outputs/manifests/raw_annotation_manifest.csv",
        "annotation_manifest_sha256",
    ),
    ("Dataset/outputs/splits/cv_splits.csv", "split_sha256"),
]:
    check(INPUTS[filename] == CFG[key], f"configured hash: {filename}")
valid = cells[cells.majority_label.isin(CLASSES)].set_index("cell_id")
cellindex = cells.set_index("cell_id")
used = [a for s in cells.annotation_ids for a in json.loads(s)]
check(
    set(used) == set(raw.annotation_id) and len(used) == len(set(used)),
    "exact unique annotation membership",
)
rawindex = raw.set_index("annotation_id")
bad = []
for r in cells.itertuples():
    sub = rawindex.loc[json.loads(r.annotation_ids)]
    counts = sub.label.value_counts()
    winners = counts[counts.eq(counts.max())].index.tolist()
    if (
        sub.annotator_id.nunique() != len(sub)
        or sub.image_id.nunique() != 1
        or sub.group_id.nunique() != 1
        or not (
            (len(winners) == 1 and winners[0] == r.majority_label)
            or (len(winners) > 1 and pd.isna(r.majority_label))
        )
    ):
        bad.append(r.cell_id)
check(not bad, "annotation membership and unique-modal targets")
partition_rows = []
support_rows = []
for fold, part in splits.groupby("outer_fold"):
    gs = {
        role: set(part[part.role.eq(role)].group_id)
        for role in ["train", "validation", "test"]
    }
    check(
        not (
            gs["train"] & gs["test"]
            or gs["train"] & gs["validation"]
            or gs["test"] & gs["validation"]
        ),
        f"group disjointness fold {fold}",
    )
    check(
        set.union(*gs.values()) == set(cells.group_id),
        f"complete group coverage fold {fold}",
    )
    for role, gids in gs.items():
        f = valid[valid.group_id.isin(gids)]
        partition_rows.append(
            {"fold": fold, "role": role, "groups": len(gids), "cells": len(f)}
        )
        for c in CLASSES:
            support_rows.append(
                {
                    "fold": fold,
                    "role": role,
                    "class": c,
                    "cells": int(f.majority_label.eq(c).sum()),
                    "groups": f[f.majority_label.eq(c)].group_id.nunique(),
                }
            )
check(
    splits[splits.role.eq("test")].group_id.value_counts().eq(1).all(),
    "one held-out fold per stored group",
)
data_flow = {
    "original_annotations": len(raw),
    "candidate_cells": len(cells),
    "retained_unique_modal": len(valid),
    "excluded_ties": len(cells) - len(valid),
    "single_annotation_retained": int(valid.num_annotators.eq(1).sum()),
    "retained_50_percent_plurality": int(valid.agreement_ratio.eq(0.5).sum()),
    "images": cells.image_id.nunique(),
    "stored_groups": cells.group_id.nunique(),
    "published_cells": 15949,
    "published_source_count": 115,
    "identity_fields_nonempty": raw[["patient_id", "slide_id", "specimen_id"]]
    .notna()
    .sum()
    .to_dict(),
}
save_json("tables/data_flow.json", data_flow)
display(pd.DataFrame([data_flow]))
export(partition_rows, "partitions.csv", 15)
export(support_rows, "class_support_by_partition.csv")
status(
    "Data/reference audit",
    "completed",
    "Internal consistency and stored-group splits verified; physical clustering and patient mapping remain unresolved.",
)

# %% [markdown]
# ## 2. Verify all saved model predictions and repair derived fields in new exports
# The original files remain untouched. The corrected exports derive label, confidence and entropy from the actual final probability vector. The raw validation/test records are checked against frozen folds and targets.

# %%
MODELS = sorted(
    p.name.removesuffix("_oof_ensemble.csv")
    for p in (ROOT / "05_Benchmark_Results").glob("*_oof_ensemble.csv")
)
OOF = {}
P = {}
RAW_TEST = {}
RAW_VAL = {}
VAL = {}
prediction_checks = []
metadata_issues = []
benchmark_rows = []
perclass_rows = []
fold_rows = []
seed_rows = []


def prediction_root(model):
    return ROOT / (
        "04_Training_Outputs/checkpoint_recovery_v1"
        if model in ["RIVA-Net", "RIVA-Net-plain", "MaxViT-T"]
        else "Dataset/outputs/separated_runs/separated_v1"
    )


for model in MODELS:
    f = (
        read_csv(ROOT / "05_Benchmark_Results" / f"{model}_oof_ensemble.csv")
        .sort_values("cell_id")
        .reset_index(drop=True)
    )
    p = prob(f)
    check(
        set(f.cell_id) == set(valid.index) and f.cell_id.is_unique,
        f"{model} OOF cohort",
    )
    check(
        np.array_equal(f.reference_target, valid.loc[f.cell_id].majority_label),
        f"{model} OOF target",
    )
    check(
        np.array_equal(f.group_id, valid.loc[f.cell_id].group_id), f"{model} OOF group"
    )
    check(
        np.array_equal(f.prediction, np.array(CLASSES)[p.argmax(1)]),
        f"{model} OOF argmax",
    )
    metadata_issues.append(
        {
            "model": model,
            "stage": "original_ensemble",
            "confidence_max_error": float(abs(f.confidence - p.max(1)).max()),
            "entropy_max_error": float(abs(f.predictive_entropy - entropy(p)).max()),
        }
    )
    f = derive(f, p)
    OOF[model] = f
    P[model] = p
    f.to_csv(OUT / "corrected_predictions" / f"{model}_oof.csv", index=False)
    for role in ["test", "validation"]:
        rf = read_csv(
            prediction_root(model) / "predictions" / f"{model}_{role}_predictions.csv"
        )
        rp = prob(rf)
        check(
            not rf.duplicated(["fold", "seed", "cell_id"]).any(),
            f"{model} {role} unique run/cell",
        )
        check(
            set(zip(rf.fold, rf.seed)) == {(i, s) for i in range(5) for s in SEEDS},
            f"{model} {role} fold/seed coverage",
        )
        check(
            np.array_equal(rf.reference_target, valid.loc[rf.cell_id].majority_label)
            and np.array_equal(rf.group_id, valid.loc[rf.cell_id].group_id),
            f"{model} {role} metadata",
        )
        check(
            np.array_equal(rf.prediction, np.array(CLASSES)[rp.argmax(1)]),
            f"{model} {role} argmax",
        )
        for (fold, seed), part in rf.groupby(["fold", "seed"]):
            expected = set(
                valid[
                    valid.group_id.isin(
                        splits[
                            splits.outer_fold.eq(fold) & splits.role.eq(role)
                        ].group_id
                    )
                ].index
            )
            check(
                set(part.cell_id) == expected,
                f"{model} {role} fold {fold} seed {seed} membership",
            )
        prediction_checks.append(
            {
                "model": model,
                "role": role,
                "rows": len(rf),
                "runs": 15,
                "sha256": INPUTS[
                    (
                        prediction_root(model)
                        / "predictions"
                        / f"{model}_{role}_predictions.csv"
                    )
                    .relative_to(ROOT)
                    .as_posix()
                ],
            }
        )
        if role == "test":
            RAW_TEST[model] = rf
            avg = ensemble(rf).set_index("cell_id").loc[f.cell_id]
            check(
                np.allclose(prob(avg), p, atol=1e-12),
                f"{model} three-seed ensemble reproduction",
            )
            for seed, g in rf.groupby("seed"):
                seed_rows.append(
                    {
                        "model": model,
                        "seed": seed,
                        **metrics(g.reference_target.map(CI).to_numpy(), prob(g)),
                    }
                )
        else:
            RAW_VAL[model] = rf
            VAL[model] = {
                fold: ensemble(g).sort_values("cell_id").reset_index(drop=True)
                for fold, g in rf.groupby("fold")
            }
    y = f.reference_target.map(CI).to_numpy()
    cm = confusion_matrix(y, p.argmax(1), labels=range(K))
    benchmark_rows.append(
        {"model": model, "groups": f.group_id.nunique(), **metrics(y, p)}
    )
    for i, c in enumerate(CLASSES):
        n = cm[i].sum()
        pp = cm[:, i].sum()
        tp = cm[i, i]
        perclass_rows.append(
            {
                "model": model,
                "class": c,
                "n": int(n),
                "groups": f.loc[y == i, "group_id"].nunique(),
                "correct": int(tp),
                "predicted_count": int(pp),
                "recall": tp / n,
                "precision": tp / pp if pp else 0,
                "f1": 2 * tp / (n + pp) if n + pp else 0,
            }
        )
    for fold, g in f.groupby("fold"):
        fold_rows.append(
            {
                "model": model,
                "fold": fold,
                **metrics(g.reference_target.map(CI).to_numpy(), prob(g)),
            }
        )
    print("Verified", model, flush=True)
bench = export(benchmark_rows, "benchmark_metrics.csv", 13)
perclass = export(perclass_rows, "per_class_metrics.csv")
fold_metrics = export(fold_rows, "fold_metrics.csv")
seed_metrics = export(seed_rows, "seed_metrics.csv")
export(prediction_checks, "raw_prediction_verification.csv")
export(metadata_issues, "original_derived_field_errors.csv", 13)
status(
    "Prediction verification",
    "completed",
    f'{len(MODELS)} models; {sum(r["rows"] for r in prediction_checks):,} raw prediction rows; corrected exports created.',
)

# %% [markdown]
# ## 3. Group bootstrap intervals, paired comparisons and influence
# Ten thousand paired group resamples estimate pooled-cell performance conditional on fitted models. Models share the same resampled groups. These intervals do not incorporate training or retrospective model-selection uncertainty. Fold/seed results are descriptive, not independent replicates.

# %%
ref = OOF["RIVA-Net"]
Y = ref.reference_target.map(CI).to_numpy()
GROUPS = sorted(ref.group_id.unique())
GI = {g: i for i, g in enumerate(GROUPS)}
GIX = ref.group_id.map(GI).to_numpy()
G = len(GROUPS)
rng = np.random.default_rng(RNG_SEED)
WEIGHTS = rng.multinomial(G, np.ones(G) / G, size=BOOT_DRAWS)
SWAPS = rng.integers(0, 2, size=(BOOT_DRAWS, G))
CMS = {}
BOOT_F1 = {}
intervals = []
class_intervals = []
for model in MODELS:
    cm = np.zeros((G, K, K), int)
    np.add.at(cm, (GIX, Y, P[model].argmax(1)), 1)
    CMS[model] = cm
    boot = np.einsum("bg,gij->bij", WEIGHTS, cm)
    tp = np.diagonal(boot, axis1=1, axis2=2)
    den = boot.sum(2) + boot.sum(1)
    f1 = np.divide(2 * tp, den, out=np.zeros_like(tp, dtype=float), where=den > 0)
    rec = np.divide(
        tp,
        boot.sum(2),
        out=np.full_like(tp, np.nan, dtype=float),
        where=boot.sum(2) > 0,
    )
    prec = np.divide(
        tp,
        boot.sum(1),
        out=np.full_like(tp, np.nan, dtype=float),
        where=boot.sum(1) > 0,
    )
    BOOT_F1[model] = f1.mean(1)
    accuracy = tp.sum(1) / boot.sum((1, 2))
    recall = rec.mean(1)
    for key, arr in [
        ("macro_f1", BOOT_F1[model]),
        ("accuracy", accuracy),
        ("macro_recall", recall),
    ]:
        intervals.append(
            {
                "model": model,
                "metric": key,
                "low": np.nanquantile(arr, 0.025),
                "high": np.nanquantile(arr, 0.975),
                "draws": BOOT_DRAWS,
                "unit": "filename group; conditional fitted predictions",
            }
        )
    for j, c in enumerate(CLASSES):
        for metric, arr in [
            ("recall", rec[:, j]),
            ("precision", prec[:, j]),
            ("f1", f1[:, j]),
        ]:
            class_intervals.append(
                {
                    "model": model,
                    "class": c,
                    "metric": metric,
                    "low": np.nanquantile(arr, 0.025),
                    "high": np.nanquantile(arr, 0.975),
                }
            )
    del boot, tp, den, f1, rec, prec
paired = []
for model in MODELS:
    if model == "RIVA-Net":
        continue
    a = CMS["RIVA-Net"]
    b = CMS[model]
    delta = float(f1cm(a.sum(0)) - f1cm(b.sum(0)))
    bd = BOOT_F1["RIVA-Net"] - BOOT_F1[model]
    change = np.einsum("bg,gij->bij", SWAPS, a - b)
    null = f1cm(b.sum(0) + change) - f1cm(a.sum(0) - change)
    paired.append(
        {
            "family": "benchmark",
            "reference": "RIVA-Net",
            "control": model,
            "difference": delta,
            "ci_low": np.quantile(bd, 0.025),
            "ci_high": np.quantile(bd, 0.975),
            "group_swap_p": (1 + np.sum(abs(null) >= abs(delta) - 1e-14))
            / (BOOT_DRAWS + 1),
            "draws": BOOT_DRAWS,
        }
    )
paired = pd.DataFrame(paired)
paired["holm_p"] = holm(paired.group_swap_p)
export(intervals, "group_metric_intervals.csv")
export(class_intervals, "group_class_intervals.csv")
export(paired, "paired_benchmark_inference.csv", 12)
influence = []
for group, j in GI.items():
    d = float(
        f1cm(CMS["RIVA-Net"].sum(0) - CMS["RIVA-Net"][j])
        - f1cm(CMS["PVTv2-B2"].sum(0) - CMS["PVTv2-B2"][j])
    )
    influence.append(
        {
            "omitted_group": group,
            "omitted_cells": int((GIX == j).sum()),
            "remaining_delta_f1": d,
        }
    )
export(
    pd.DataFrame(influence).sort_values("remaining_delta_f1"), "leave_one_group_out.csv"
)
lofo = []
for fold in range(5):
    mask = ~ref.fold.eq(fold).to_numpy()
    row = {"omitted_fold": fold}
    for model in ["RIVA-Net", "RIVA-Net-plain", "PVTv2-B2"]:
        row[model] = f1_score(
            Y[mask],
            P[model][mask].argmax(1),
            labels=range(K),
            average="macro",
            zero_division=0,
        )
    lofo.append(row)
export(lofo, "leave_one_fold_out.csv", 5)
fig, ax = plt.subplots(figsize=(8, 5))
a = paired.sort_values("difference")
v = a.difference.to_numpy()
ax.errorbar(
    v,
    np.arange(len(a)),
    xerr=np.stack([v - a.ci_low.to_numpy(), a.ci_high.to_numpy() - v]),
    fmt="o",
    capsize=3,
)
ax.set_yticks(range(len(a)), a.control)
ax.axvline(0, color="red", ls="--")
ax.set(
    xlabel="RIVA-Net minus control, pooled macro-F1",
    title="Conditional paired group-bootstrap 95% intervals",
)
figure(fig, "paired_comparison_intervals")
status(
    "Conditional group inference",
    "completed",
    "10,000 bootstrap/group-swap draws; Holm within benchmark family; fold/group influence exported.",
)

# %% [markdown]
# ## 4. Agreement, ambiguity and supervision targets
# Agreement strata have different class and source distributions. Their performance differences are descriptive and cannot identify a causal label-noise ceiling. Tied candidates do not have a hard evaluation target.

# %%
vote = np.stack(cells.soft_label_vector.map(json.loads))
n = cells.num_annotators.to_numpy()
eligible = n > 1
counts = vote[eligible] * n[eligible, None]
totals = counts.sum(0)
N = totals.sum()
observed = np.sum((n[eligible] ** 2 - (counts**2).sum(1)) / (n[eligible] - 1)) / N
expected = (N * N - (totals**2).sum()) / (N * (N - 1))
alpha = 1 - observed / expected
agreement_rows = []
experts = sorted(raw.annotator_id.unique())
cell_annotations = []
for r in cells.itertuples():
    part = rawindex.loc[json.loads(r.annotation_ids)]
    cell_annotations.append({x.annotator_id: x.label for x in part.itertuples()})
for i, a in enumerate(experts):
    for b in experts[i + 1 :]:
        both = [d for d in cell_annotations if a in d and b in d]
        aa = [d[a] for d in both]
        bb = [d[b] for d in both]
        agreement_rows.append(
            {
                "annotator_a": a,
                "annotator_b": b,
                "shared_cells": len(both),
                "exact_agreement": np.mean(np.array(aa) == np.array(bb)),
                "nominal_kappa": cohen_kappa_score(aa, bb, labels=CLASSES),
            }
        )
export(agreement_rows, "pairwise_annotator_agreement.csv", 6)
save_json(
    "tables/nominal_krippendorff_alpha.json",
    {
        "alpha": alpha,
        "eligible_cells": int(eligible.sum()),
        "eligible_ratings": int(N),
        "note": "Nominal alpha over multiply annotated local clusters; no independent reference.",
    },
)
strata = []
meta = valid.loc[ref.cell_id]
masks = {
    "single_annotation": meta.num_annotators.eq(1).to_numpy(),
    "multiple_unanimous": (
        meta.num_annotators.gt(1) & meta.agreement_ratio.eq(1)
    ).to_numpy(),
    "multiple_disagreement": (
        meta.num_annotators.gt(1) & meta.agreement_ratio.lt(1)
    ).to_numpy(),
}
for model in MODELS:
    for key, mask in masks.items():
        strata.append(
            {
                "model": model,
                "stratum": key,
                "groups": ref.loc[mask, "group_id"].nunique(),
                **metrics(Y[mask], P[model][mask]),
            }
        )
export(strata, "agreement_stratum_performance.csv")
export(
    cells.groupby(["num_annotators", "majority_tied"]).size().reset_index(name="cells"),
    "reference_inclusion_strata.csv",
)
status(
    "Annotation disagreement",
    "completed",
    "Pairwise agreement, nominal alpha and model performance strata computed; hard-label consensus training was not performed.",
)

# %% [markdown]
# ## 5. Historical CAHC-Net ablations
# These experiments belong to the historical CAHC-Net architecture and are not RIVA-Net gate or consensus-training ablations. Their saved cohorts are checked before inference. No new ablation training occurs.

# %%
ablation_metrics = []
ablation_pairs = []
for family, reference in [("component", "full_cbamplus"), ("balancing", "CE_Natural")]:
    paths = sorted((ROOT / "07_Ablation_Studies").glob(f"{family}_*_ensemble.csv"))
    family_cms = {}
    for path in paths:
        variant = path.name.removeprefix(family + "_").removesuffix("_ensemble.csv")
        f = read_csv(path).sort_values("cell_id").reset_index(drop=True)
        check(
            np.array_equal(f.cell_id, ref.cell_id)
            and np.array_equal(f.reference_target, ref.reference_target)
            and np.array_equal(f.group_id, ref.group_id),
            f"historical {family} {variant} cohort",
        )
        p = prob(f)
        cm = np.zeros((G, K, K), int)
        np.add.at(cm, (GIX, Y, p.argmax(1)), 1)
        family_cms[variant] = cm
        ablation_metrics.append(
            {
                "architecture": "historical CAHC-Net",
                "family": family,
                "variant": variant,
                **metrics(Y, p),
            }
        )
    a = family_cms[reference]
    aboot = f1cm(np.einsum("bg,gij->bij", WEIGHTS, a))
    for control, b in family_cms.items():
        if control == reference:
            continue
        delta = float(f1cm(a.sum(0)) - f1cm(b.sum(0)))
        bd = aboot - f1cm(np.einsum("bg,gij->bij", WEIGHTS, b))
        change = np.einsum("bg,gij->bij", SWAPS, a - b)
        null = f1cm(b.sum(0) + change) - f1cm(a.sum(0) - change)
        ablation_pairs.append(
            {
                "family": family,
                "reference": reference,
                "control": control,
                "difference": delta,
                "ci_low": np.quantile(bd, 0.025),
                "ci_high": np.quantile(bd, 0.975),
                "group_swap_p": (1 + np.sum(abs(null) >= abs(delta) - 1e-14))
                / (BOOT_DRAWS + 1),
            }
        )
ablation_pairs = pd.DataFrame(ablation_pairs)
for _, idx in ablation_pairs.groupby("family").groups.items():
    ablation_pairs.loc[idx, "holm_p"] = holm(ablation_pairs.loc[idx, "group_swap_p"])
export(ablation_metrics, "historical_ablation_metrics.csv", 16)
export(ablation_pairs, "historical_ablation_inference.csv", 14)
status(
    "Historical ablations",
    "completed",
    "Saved component and balancing families evaluated; no claim that these isolate final RIVA-Net components.",
)

# %% [markdown]
# ## 6. Calibration using saved development temperatures only
# No new temperature is fitted. Existing fold-specific temperatures are applied to each three-seed ensemble after validating their recorded validation-source hashes. Calibration reuses development validation data; it is not independent calibration.

# %%
temperatures = read_csv(ROOT / "RIVANet_Analysis/11_Calibration/temperatures.csv")
calrows = []
classcal = []
CAL = {}


def class_ece(p, y, j, bins=15):
    v = p[:, j]
    a = np.minimum((v * bins).astype(int), bins - 1)
    return float(
        abs(np.bincount(a, weights=(y == j).astype(float) - v, minlength=bins)).sum()
        / len(y)
    )


for model in MODELS:
    f = OOF[model]
    q = np.zeros_like(P[model])
    temps = temperatures[temperatures.model.eq(model)]
    check(set(temps.fold) == set(range(5)), f"{model} saved temperature folds")
    for r in temps.itertuples():
        vp = (
            prediction_root(model)
            / "predictions"
            / f"{model}_validation_predictions.csv"
        )
        check(
            INPUTS[vp.relative_to(ROOT).as_posix()] == r.fit_source_sha256,
            f"{model} temperature validation provenance fold {r.fold}",
        )
        mask = f.fold.eq(r.fold).to_numpy()
        q[mask] = softmax(
            np.log(np.clip(P[model][mask], 1e-15, 1)) / r.temperature, axis=1
        )
    CAL[model] = q
    corrected = derive(f, q)
    corrected["original_probabilities"] = f.probabilities
    corrected.to_csv(
        OUT / "corrected_predictions" / f"{model}_calibrated.csv", index=False
    )
    for stage, p in [("before", P[model]), ("after", q)]:
        calrows.append({"model": model, "stage": stage, **calibration(p, Y)})
        for j, c in enumerate(CLASSES):
            classcal.append(
                {
                    "model": model,
                    "stage": stage,
                    "class": c,
                    "ovr_ece": class_ece(p, Y, j),
                    "ovr_brier": float(((p[:, j] - (Y == j)) ** 2).mean()),
                }
            )
export(calrows, "calibration_summary.csv", 26)
export(classcal, "classwise_calibration.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for stage, p in [("Before", P["RIVA-Net"]), ("After", CAL["RIVA-Net"])]:
    confidence = p.max(1)
    ok = p.argmax(1) == Y
    ix = np.minimum((confidence * 15).astype(int), 14)
    x = []
    y = []
    for j in range(15):
        mask = ix == j
        if mask.any():
            x.append(confidence[mask].mean())
            y.append(ok[mask].mean())
    axes[0].plot(x, y, "o-", label=stage)
axes[0].plot([0, 1], [0, 1], "--", color="gray")
axes[0].set(
    xlabel="Mean top-label confidence",
    ylabel="Observed accuracy",
    title="Retrospective development calibration",
)
axes[0].legend()
for mask, label in [
    (P["RIVA-Net"].argmax(1) == Y, "Correct"),
    (P["RIVA-Net"].argmax(1) != Y, "Incorrect"),
]:
    axes[1].hist(
        P["RIVA-Net"][mask].max(1),
        bins=np.linspace(0, 1, 21),
        alpha=0.5,
        density=True,
        label=label,
    )
axes[1].set(
    xlabel="Final-pipeline confidence", ylabel="Density", title="Confidence overlap"
)
axes[1].legend()
figure(fig, "calibration_and_confidence")
status(
    "Calibration",
    "completed",
    "Saved fold-specific temperatures reused, no fitting; corrected metadata exported for all 13 models.",
)

# %% [markdown]
# ## 7. Error detection, risk-coverage and development-selected referral
# Uncertainty measures are derived afresh from each probability ensemble. Ensemble mutual information uses three seed models. The 80% development-coverage quantile is fixed without test tuning; actual test coverage may differ. Referral is a cell-level simulation.

# %%
UQ = {}
uqrows = []
operating = []
operating_classes = []
risk_summaries = []


def uncertainty_measures(rawframe, ens):
    ids = ens.cell_id
    members = np.stack(
        [
            prob(rawframe[rawframe.seed.eq(s)].set_index("cell_id").loc[ids])
            for s in SEEDS
        ]
    )
    mean = members.mean(0)
    h = entropy(mean)
    return {
        "confidence": 1 - mean.max(1),
        "entropy": h,
        "ensemble_mi": np.maximum(0, h - entropy(members).mean(0)),
    }


def risk_curve(error, u):
    order = np.argsort(u, kind="stable")
    uu = u[order]
    ends = np.r_[np.flatnonzero(np.diff(uu) != 0) + 1, len(u)]
    risk = np.cumsum(error[order])[ends - 1] / ends
    coverage = ends / len(u)
    aurc = float(np.sum(risk * np.diff(np.r_[0, coverage])))
    oracle = np.sort(error)
    oracle_aurc = float(np.mean(np.cumsum(oracle) / np.arange(1, len(error) + 1)))
    return (
        pd.DataFrame({"coverage": coverage, "risk": risk, "threshold": uu[ends - 1]}),
        aurc,
        aurc - oracle_aurc,
    )


for model in MODELS:
    f = OOF[model]
    u = uncertainty_measures(RAW_TEST[model], f)
    UQ[model] = u
    error = P[model].argmax(1) != Y
    multi = valid.loc[f.cell_id].num_annotators.gt(1).to_numpy()
    rho = spearmanr(f.expert_entropy.to_numpy()[multi], u["entropy"][multi]).statistic
    for method, values in u.items():
        uqrows.append(
            {
                "model": model,
                "method": method,
                "error_auroc": roc_auc_score(error, values),
                "error_ap": average_precision_score(error, values),
                "error_prevalence": error.mean(),
                "expert_entropy_spearman_multiply_annotated": rho,
            }
        )
        curve, aurc, excess = risk_curve(error, values)
        curve.to_csv(
            OUT / "tables" / f"risk_coverage_{model}_{method}.csv", index=False
        )
        risk_summaries.append(
            {"model": model, "method": method, "aurc": aurc, "excess_aurc": excess}
        )
    for fold in range(5):
        v = VAL[model][fold]
        rv = RAW_VAL[model][RAW_VAL[model].fold.eq(fold)]
        vu = uncertainty_measures(rv, v)
        mask = f.fold.eq(fold).to_numpy()
        ft = f[mask]
        pt = P[model][mask]
        yt = Y[mask]
        for method in u:
            threshold = float(np.quantile(vu[method], 0.8, method="higher"))
            keep = u[method][mask] <= threshold
            row = {
                "model": model,
                "method": method,
                "fold": fold,
                "validation_threshold": threshold,
                "test_n": len(ft),
                "accepted_n": int(keep.sum()),
                "coverage": keep.mean(),
                "referral_rate": 1 - keep.mean(),
            }
            if keep.any():
                row.update(
                    {
                        "accepted_" + k: val
                        for k, val in metrics(yt[keep], pt[keep]).items()
                    }
                )
            operating.append(row)
            for j, c in enumerate(CLASSES):
                m = yt == j
                accepted = m & keep
                tp = int((accepted & (pt.argmax(1) == j)).sum())
                a = int(accepted.sum())
                n = int(m.sum())
                operating_classes.append(
                    {
                        "model": model,
                        "method": method,
                        "fold": fold,
                        "class": c,
                        "n": n,
                        "accepted": a,
                        "accepted_correct_exact": tp,
                        "coverage": a / n if n else np.nan,
                        "exact_recall_among_accepted": tp / a if a else np.nan,
                        "accepted_correct_fraction_of_class": tp / n if n else np.nan,
                        "accepted_predicted_lesion_fraction": (
                            np.isin(pt.argmax(1)[accepted], [3, 4, 5, 6, 7]).mean()
                            if a
                            else np.nan
                        ),
                    }
                )
export(uqrows, "uncertainty_error_detection.csv")
export(risk_summaries, "risk_coverage_summary.csv")
export(operating, "validation_selected_operating_points.csv")
export(operating_classes, "selective_per_class.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for model in ["RIVA-Net", "RIVA-Net-plain", "PVTv2-B2"]:
    curve, _, _ = risk_curve(P[model].argmax(1) != Y, UQ[model]["confidence"])
    axes[0].plot(curve.coverage, curve.risk, label=model)
for method, u in UQ["RIVA-Net"].items():
    a, b, _ = roc_curve(P["RIVA-Net"].argmax(1) != Y, u)
    axes[1].plot(a, b, label=method)
axes[0].set(
    xlabel="Retained coverage",
    ylabel="Exact-class error rate",
    title="Confidence risk-coverage",
)
axes[1].set(
    xlabel="False-positive rate",
    ylabel="Error-detection sensitivity",
    title="Final pipeline: uncertainty ranks errors",
)
for ax in axes:
    ax.legend(fontsize=8)
    ax.grid(alpha=0.15)
figure(fig, "selective_prediction_and_error_detection")
status(
    "Uncertainty/referral",
    "completed",
    "13 models, three uncertainty measures, validation-only operating thresholds and class-specific referral outcomes.",
)

# %% [markdown]
# ## 8. Error analysis, ROC/PR curves, class and fold diagnostics
# Binary lesion/high-grade summaries are exploratory regroupings of the eight-class outputs. They are not patient-level screening sensitivity or independently optimized binary tasks.

# %%
cm = CMS["RIVA-Net"].sum(0)
pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
    OUT / "tables" / "RIVA-Net_confusion.csv"
)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, a, title in [
    (axes[0], cm, "Counts"),
    (axes[1], cm / cm.sum(1, keepdims=True), "Row-normalized recall"),
]:
    im = ax.imshow(a, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.045)
    ax.set_xticks(range(K), CLASSES, rotation=55)
    ax.set_yticks(range(K), CLASSES)
    ax.set(xlabel="Predicted", ylabel="Unique-modal reference", title=title)
    for i in range(K):
        for j in range(K):
            ax.text(
                j,
                i,
                f"{a[i,j]:.2f}" if title.startswith("Row") else str(a[i, j]),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if a[i, j] > a.max() / 2 else "black",
            )
figure(fig, "confusion_matrices")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
curve_rows = []
for j, c in enumerate(CLASSES):
    a, b, t = roc_curve(Y == j, P["RIVA-Net"][:, j])
    pr, re, th = precision_recall_curve(Y == j, P["RIVA-Net"][:, j])
    axes[0].plot(a, b, label=c)
    axes[1].plot(re, pr, label=c)
    curve_rows.extend(
        {"class": c, "curve": "ROC", "x": x, "y": v, "threshold": tt}
        for x, v, tt in zip(a, b, t)
    )
    curve_rows.extend(
        {"class": c, "curve": "PR", "x": x, "y": v, "threshold": tt}
        for x, v, tt in zip(re, pr, np.r_[th, np.nan])
    )
axes[0].set(
    xlabel="False-positive rate",
    ylabel="Recall",
    title="Final pipeline one-vs-rest ROC",
)
axes[1].set(
    xlabel="Recall", ylabel="Precision", title="Final pipeline precision-recall"
)
for ax in axes:
    ax.legend(fontsize=8)
    ax.grid(alpha=0.15)
figure(fig, "multiclass_roc_pr")
pd.DataFrame(curve_rows).to_csv(
    OUT / "tables" / "RIVA-Net_ROC_PR_coordinates.csv", index=False
)
binary = []
for task, pos in [("lesion", [3, 4, 5, 6, 7]), ("high_grade", [5, 6, 7])]:
    truth = np.isin(Y, pos)
    for model in MODELS:
        score = P[model][:, pos].sum(1)
        pred = np.isin(P[model].argmax(1), pos)
        bcm = confusion_matrix(truth, pred, labels=[False, True])
        tn, fp, fn, tp = bcm.ravel()
        binary.append(
            {
                "model": model,
                "task": task,
                "rule": "regrouped eight-way argmax; not a fitted binary threshold",
                "sensitivity": tp / (tp + fn),
                "specificity": tn / (tn + fp),
                "precision": tp / (tp + fp) if tp + fp else 0,
                "auroc_sum_of_class_probabilities": roc_auc_score(truth, score),
                "ap_sum_of_class_probabilities": average_precision_score(truth, score),
                "tp": tp,
                "fn": fn,
                "tn": tn,
                "fp": fp,
            }
        )
export(binary, "exploratory_binary_regrouping.csv")
errors = ref.copy()
errors["correct"] = P["RIVA-Net"].argmax(1) == Y
errors["negative_log_reference_probability"] = -np.log(
    np.clip(P["RIVA-Net"][np.arange(len(Y)), Y], 1e-15, 1)
)
errors.to_csv(OUT / "tables" / "RIVA-Net_case_errors.csv", index=False)
export(
    errors.groupby("group_id")
    .agg(
        n=("correct", "size"),
        accuracy=("correct", "mean"),
        mean_nll=("negative_log_reference_probability", "mean"),
    )
    .reset_index()
    .sort_values("accuracy"),
    "group_error_summary.csv",
)
export(
    errors[~errors.correct]
    .sort_values("confidence", ascending=False)
    .groupby("reference_target", sort=False)
    .head(8),
    "high_confidence_errors.csv",
)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
c = perclass[perclass.model.eq("RIVA-Net")]
axes[0].bar(
    c["class"],
    c.recall,
    color=["#d3544b" if x in ["ASC-US", "ASC-H"] else "#237f90" for x in c["class"]],
)
axes[0].tick_params(axis="x", rotation=45)
axes[0].set(ylabel="Recall", ylim=(0, 1), title="Exact-class recall")
for model in ["RIVA-Net", "RIVA-Net-plain", "PVTv2-B2"]:
    f = fold_metrics[fold_metrics.model.eq(model)].sort_values("fold")
    axes[1].plot(f.fold, f.macro_f1, "o-", label=model)
axes[1].set(xlabel="Stored outer fold", ylabel="Macro-F1", title="Fold dependence")
axes[1].legend(fontsize=8)
figure(fig, "class_and_fold_performance")
status(
    "Error analysis/curves",
    "completed",
    "Per-case errors, group errors, ROC/PR, class/fold diagnostics and exploratory binary regroupings exported.",
)

# %% [markdown]
# ## 9. Reanalyse completed robustness and shortcut-sensitivity outputs
# Repeated conditions are not independent cases. These results concern the plain seed model on a small class-stratified sample; perturbation label preservation was not independently assessed. Region-causal conclusions require genuine validated masks.

# %%
robust = read_csv(
    ROOT / "RIVANet_Analysis/13_Robustness/perturbation_predictions_full_research.csv"
)
robust_rows = []
for (condition, severity), f in robust.groupby(["condition", "severity"]):
    p = prob(f)
    robust_rows.append(
        {
            "condition": condition,
            "severity": severity,
            "unique_cells": f.cell_id.nunique(),
            "groups": f.group_id.nunique(),
            **metrics(f.reference_target.map(CI).to_numpy(), p),
        }
    )
export(robust_rows, "saved_robustness_recomputed.csv", 13)
shortcut = read_csv(
    ROOT
    / "RIVANet_Analysis/14_Shortcut_Learning/shortcut_sensitivity_full_research.csv"
)
export(shortcut, "saved_shortcut_sensitivity.csv")
save_json(
    "tables/sensitivity_scope.json",
    {
        "robustness_rows": len(robust),
        "robustness_cells": robust.cell_id.nunique(),
        "robustness_groups": robust.group_id.nunique(),
        "shortcut_rows": len(shortcut),
        "shortcut_cells": shortcut.cell_id.nunique() if "cell_id" in shortcut else None,
        "interpretation": "Exploratory perturbation sensitivity, not acquisition-site validation or causal shortcut evidence.",
    },
)
status(
    "Saved robustness/shortcut analysis",
    "completed",
    "Existing outputs reanalysed; no new scanner/site or causal-region claim.",
)

# %% [markdown]
# ## 10. Training-history inspection without training
# Only recorded epoch metrics are plotted. Missing historical accuracy, validation loss or learning-rate values are not reconstructed or interpolated.

# %%
history_rows = []
final_hist = []
for model in MODELS:
    base = prediction_root(model) / "checkpoints" / model
    for fold in range(5):
        for seed in SEEDS:
            hp = base / f"fold_{fold}" / f"seed_{seed}" / "training_history.csv"
            if not hp.exists():
                continue
            h = read_csv(hp)
            if "val_macro_f1" not in h or not len(h):
                continue
            best = h.loc[h.val_macro_f1.idxmax()]
            history_rows.append(
                {
                    "model": model,
                    "fold": fold,
                    "seed": seed,
                    "epochs": len(h),
                    "best_epoch_zero_based": int(best.epoch),
                    "best_validation_macro_f1": float(best.val_macro_f1),
                    "last_validation_macro_f1": float(h.val_macro_f1.iloc[-1]),
                    "recorded_columns": json.dumps(h.columns.tolist()),
                }
            )
            if model == "RIVA-Net":
                final_hist.append(h.assign(fold=fold, seed=seed))
export(history_rows, "training_history_diagnostics.csv")
if final_hist:
    hh = pd.concat(final_hist)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for (fold, seed), g in hh.groupby(["fold", "seed"]):
        axes[0].plot(g.epoch + 1, g.train_loss, alpha=0.4, lw=0.8)
        axes[1].plot(g.epoch + 1, g.val_macro_f1, alpha=0.4, lw=0.8)
    axes[0].set(
        xlabel="Epoch",
        ylabel="Recorded training loss",
        title="Historical RIVA-Net runs",
    )
    axes[1].set(
        xlabel="Epoch",
        ylabel="Recorded validation macro-F1",
        title="EMA single-view selection metric",
    )
    figure(fig, "recorded_training_history")
status(
    "Training histories",
    "completed",
    "Read-only inspection; no models trained and missing historical curves left missing.",
)
