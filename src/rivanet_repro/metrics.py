"""Classification, calibration and uncertainty metrics for eight classes."""

import json
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score

CLASSES = ["NILM", "ENDO", "INFL", "ASC-US", "LSIL", "ASC-H", "HSIL", "SCC"]
SEEDS = [42, 123, 2026]


def probabilities(frame):
    p = np.stack(frame.probabilities.map(json.loads)).astype(float)
    if p.shape != (len(frame), 8) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Invalid eight-class probability array")
    if np.max(abs(p.sum(1) - 1)) > 2e-5:
        raise ValueError("Probabilities do not sum to one")
    return p / p.sum(1, keepdims=True)


def softmax(x):
    x = np.asarray(x, dtype=float)
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def entropy(p):
    return -(p * np.log(np.clip(p, 1e-15, 1))).sum(axis=-1)


def f1_from_confusion(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(-1) + cm.sum(-2)
    return np.divide(
        2 * tp, den, out=np.zeros_like(den, dtype=float), where=den > 0
    ).mean(axis=-1)


def calibration(y, p):
    confidence = p.max(1)
    correct = p.argmax(1) == y
    bins = np.minimum((confidence * 15).astype(int), 14)
    ece = np.abs(
        np.bincount(bins, weights=correct - confidence, minlength=15)
    ).sum() / len(y)
    return dict(
        ece=float(ece),
        nll=float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-15, 1)).mean()),
        brier=float(((p - np.eye(8)[y]) ** 2).sum(1).mean()),
    )


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    cm = confusion_matrix(y, p.argmax(1), labels=range(8))
    support = cm.sum(1)
    au = [
        roc_auc_score(y == j, p[:, j]) if 0 < (y == j).sum() < len(y) else np.nan
        for j in range(8)
    ]
    ap = [
        average_precision_score(y == j, p[:, j]) if (y == j).any() else np.nan
        for j in range(8)
    ]
    recall = np.divide(np.diag(cm), support, out=np.zeros(8), where=support > 0)
    return dict(
        n=len(y),
        accuracy=float((p.argmax(1) == y).mean()),
        macro_f1=float(f1_from_confusion(cm)),
        macro_recall=float(recall.mean()),
        macro_auroc=float(np.mean(au)),
        macro_ap=float(np.mean(ap)),
        **calibration(y, p)
    )


def holm(pvalues):
    p = np.asarray(pvalues)
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(
        1, np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    )
    return out


def uncertainty(raw, ensemble):
    members = np.stack(
        [
            probabilities(
                raw[raw.seed.eq(s)].set_index("cell_id").loc[ensemble.cell_id]
            )
            for s in SEEDS
        ]
    )
    mean = members.mean(0)
    h = entropy(mean)
    return dict(
        confidence=1 - mean.max(1),
        entropy=h,
        ensemble_mi=np.maximum(0, h - entropy(members).mean(0)),
    )


def risk_curve(error, u):
    order = np.argsort(u, kind="stable")
    uu = u[order]
    ends = np.r_[np.flatnonzero(np.diff(uu) != 0) + 1, len(u)]
    risk = np.cumsum(error[order])[ends - 1] / ends
    coverage = ends / len(u)
    aurc = float(np.sum(risk * np.diff(np.r_[0, coverage])))
    oracle = np.sort(error)
    return (
        coverage,
        risk,
        uu[ends - 1],
        aurc,
        aurc - float(np.mean(np.cumsum(oracle) / np.arange(1, len(error) + 1))),
    )
