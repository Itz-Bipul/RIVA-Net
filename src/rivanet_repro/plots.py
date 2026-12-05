"""Regenerate numerical figures from recorded or independently recomputed tables.
Diagram Figures 1/2 remain editable draw.io assets. XAI plates reuse stored arrays;
they do not call a neural network or calculate new attributions.
"""

from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from PIL import Image


def render_all(repo, output, analysis_dir=None):
    repo = Path(repo)
    OUT = Path(output)
    OUT.mkdir(parents=True, exist_ok=True)
    SRC = repo / "data"
    analysis_dir = Path(analysis_dir) if analysis_dir else None
    if analysis_dir is not None and (analysis_dir / "verification.json").exists():
        if (
            json.loads((analysis_dir / "verification.json").read_text())[
                "bootstrap_draws"
            ]
            != 10000
        ):
            raise ValueError(
                "Publication figure legends specify 10,000 resamples. Regenerate with --draws 10000 first."
            )
    (OUT / "plot_data").mkdir(exist_ok=True)
    legends = {}
    for filename in ["Figure_Captions_Main.txt", "Figure_Captions_Supplementary.txt"]:
        text = (repo / "docs/legends" / filename).read_text(encoding="utf-8")
        legends.update(
            {
                m[1]: m[2].strip()
                for m in re.finditer(
                    r"Figure (S?\d+)\. (.*?)(?=\n\nFigure S?\d+\.|\Z)", text, re.S
                )
            }
        )
    CHECKS = []
    CAM_DISPLAY_RECORDS = []
    font = (
        "Arial"
        if any(x.name == "Arial" for x in matplotlib.font_manager.fontManager.ttflist)
        else "DejaVu Sans"
    )
    plt.rcParams.update(
        {
            "font.family": font,
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.25,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.unicode_minus": False,
            "image.interpolation": "none",
        }
    )
    MM = 1 / 25.4
    BLUE = "#0072B2"
    ORANGE = "#D55E00"
    TEAL = "#009E73"
    PURPLE = "#AA4499"
    GRAY = "#6A737D"
    COLORS = [BLUE, TEAL, "#56B4E9", ORANGE, "#E69F00", PURPLE, "#332288", "#882255"]
    CLASSES = ["NILM", "ENDO", "INFL", "ASC-US", "LSIL", "ASC-H", "HSIL", "SCC"]

    def load(name):
        path = analysis_dir / name if analysis_dir is not None else None
        return pd.read_csv(
            path
            if path is not None and path.exists()
            else repo / "results/analysis_tables" / name
        )

    def js(name):
        return json.loads(
            (repo / "results/analysis_tables" / Path(name).name).read_text(
                encoding="utf-8"
            )
        )

    def check(name, value):
        CHECKS.append({"check": name, "passed": bool(value)})
        if not value:
            raise AssertionError(name)

    def panel(ax, letter, title):
        ax.set_title(letter + "  " + title, loc="left", fontweight="bold", pad=9)

    def grid(ax, axis="x"):
        ax.grid(axis=axis, color="#E4E8EC", lw=0.55)
        ax.set_axisbelow(True)

    def plotdata(name, frame):
        (
            OUT / "plot_data" / (name.replace("Figure_4", "Figure_5") + ".json")
        ).write_text(frame.to_json(orient="records", indent=2), encoding="utf-8")

    def savefig(fig, key, title, caption, sources, supp=False, combo=False):
        mapping = {
            "Figure_2": "Figure_3",
            "Figure_3": "Figure_4",
            "Figure_4": "Figure_5",
            "Figure_S5": "Figure_S4",
            "Figure_S6": "Figure_S5",
            "Figure_S7": "Figure_S6",
        }
        final = mapping.get(key, key)
        caption = legends.get(final.removeprefix("Figure_"), caption)
        if final == "Figure_5":
            fig.suptitle(
                "Panels B to D: before temperature scaling",
                x=0.99,
                ha="right",
                fontsize=7,
                color="#53647b",
            )
        fig.savefig(
            OUT / (final + ".pdf"),
            metadata={
                "Title": title,
                "Subject": caption,
                "Creator": "RIVA-Net analysis",
            },
        )
        fig.savefig(OUT / (final + ".svg"))
        fig.savefig(OUT / (final + ".png"), dpi=300)
        (OUT / (final + "_caption.txt")).write_text(caption, encoding="utf-8")
        plt.close(fig)
        print("Rendered", final, flush=True)

    flow = js("tables/data_flow.json")
    bench = load("benchmark_metrics.csv").set_index("model")
    intervals = load("group_metric_intervals.csv")
    pc = (
        load("per_class_metrics.csv")
        .query("model=='RIVA-Net'")
        .set_index("class")
        .loc[CLASSES]
    )
    cic = load("group_class_intervals.csv").query("model=='RIVA-Net'")
    cm = (
        load("RIVA-Net_confusion.csv")
        .set_index("Unnamed: 0")
        .loc[CLASSES, CLASSES]
        .to_numpy()
    )
    pair = load("paired_benchmark_inference.csv")
    inference = load("inference_only_ablation_metrics.csv")
    inferpairs = load("inference_only_ablation_inference.csv")
    timing = load("measured_inference_efficiency.csv")
    check(
        "Confusion counts reconcile retained references",
        cm.sum() == flow["retained_unique_modal"] == 14866,
    )
    check(
        "Per-class support reconciles confusion rows",
        np.array_equal(cm.sum(1), pc["n"]),
    )
    check(
        "Accuracy reproduces final benchmark",
        abs(np.trace(cm) / cm.sum() - bench.loc["RIVA-Net", "accuracy"]) < 1e-12,
    )
    check(
        "Classwise F1 reproduces macro-F1",
        abs(pc.f1.mean() - bench.loc["RIVA-Net", "macro_f1"]) < 1e-12,
    )
    check(
        "Five disjoint outer-test partitions total retained cells",
        load("partitions.csv").query("role=='test'").cells.sum() == 14866,
    )
    CONDITIONAL = "95% intervals use 10,000 filename-group bootstrap draws, conditional on the existing fitted predictions. Patient identities and training/model-selection uncertainty are not established by this resampling."

    # FIGURE 2: unconditional model scores and paired contrasts are distinct panels.
    order = bench.sort_values("macro_f1", ascending=False).index.tolist()
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(180 * MM, 112 * MM),
        gridspec_kw={"width_ratios": [1, 1.15]},
        layout="constrained",
    )
    ax = axes[0]
    for y, m in enumerate(order):
        r = intervals.query("model==@m and metric=='macro_f1'").iloc[0]
        v = bench.loc[m, "macro_f1"]
        c = ORANGE if m == "RIVA-Net" else TEAL if m == "RIVA-Net-plain" else BLUE
        ax.errorbar(
            v, y, xerr=[[v - r.low], [r.high - v]], fmt="o", ms=4, c=c, capsize=2
        )
    ax.set(
        yticks=np.arange(len(order)),
        yticklabels=order,
        xlabel="Macro-F1 (95% group-bootstrap interval)",
        xlim=(0.20, 0.46),
    )
    ax.invert_yaxis()
    grid(ax)
    panel(ax, "A", "Observed benchmark performance")
    ps = pair.sort_values("difference")
    ax = axes[1]
    for y, r in enumerate(ps.itertuples()):
        ax.errorbar(
            r.difference,
            y,
            xerr=[[r.difference - r.ci_low], [r.ci_high - r.difference]],
            fmt="o",
            ms=4,
            c=ORANGE if r.control == "PVTv2-B2" else BLUE,
            capsize=2,
        )
    ax.axvline(0, color=GRAY, lw=0.8, ls="--")
    ax.set(
        yticks=range(len(ps)),
        yticklabels=ps.control,
        xlabel="Macro-F1 difference: final RIVA-Net − comparator",
    )
    ax.invert_yaxis()
    grid(ax)
    panel(ax, "B", "Paired differences; unadjusted intervals")
    savefig(
        fig,
        "Figure_2",
        "Benchmark performance and paired differences",
        "(A) Pooled out-of-fold macro-F1 for all 13 saved pipelines on 14,866 retained references. (B) Paired differences between final RIVA-Net and each comparator. Intervals are unadjusted percentile bootstrap intervals; multiplicity-adjusted group-swap p values are supplied in Table S2. The comparison with PVTv2-B2 is inconclusive. Baseline pretraining and training recipes differ, so these comparisons do not isolate architectural effects. "
        + CONDITIONAL,
        [
            "tables/benchmark_metrics.csv",
            "tables/group_metric_intervals.csv",
            "tables/paired_benchmark_inference.csv",
        ],
    )

    # FIGURE 3: explicitly disclose the reference rather than using clinical diagnosis language.
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(180 * MM, 101 * MM),
        gridspec_kw={"width_ratios": [1.35, 1]},
        layout="constrained",
    )
    norm = cm / cm.sum(1, keepdims=True)
    ax = axes[0]
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(8):
        for j in range(8):
            ax.text(
                j,
                i,
                f"{norm[i,j]*100:.1f}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if norm[i, j] > 0.55 else "#203341",
            )
    ax.set(
        xticks=range(8),
        yticks=range(8),
        xticklabels=CLASSES,
        yticklabels=CLASSES,
        xlabel="Predicted category",
        ylabel="Unique modal reference",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    panel(ax, "A", "Row-normalized confusion (%)")
    ax = axes[1]
    for i, c in enumerate(CLASSES):
        r = cic.query("`class`==@c and metric=='recall'").iloc[0]
        v = pc.loc[c, "recall"]
        ax.errorbar(
            v,
            i,
            xerr=[[v - r.low], [r.high - v]],
            fmt="o",
            c=ORANGE if c in ["ASC-US", "ASC-H"] else BLUE,
            ms=4,
            capsize=2,
        )
    ax.set(
        yticks=range(8),
        yticklabels=[f'{c}  (n={pc.loc[c,"n"]:,})' for c in CLASSES],
        xlim=(-0.02, 1.02),
        xlabel="Class recall (95% group-bootstrap interval)",
    )
    ax.invert_yaxis()
    grid(ax)
    panel(ax, "B", "Support and classwise recall")
    savefig(
        fig,
        "Figure_3",
        "Classwise errors and recall",
        "(A) Confusion matrix normalized within each reference row; cell annotations are percentages, and raw counts are preserved in the source data. (B) Class recall with support and 95% group-bootstrap intervals. ASC-US and ASC-H recall are 5/178 and 23/260, respectively. Reference categories derive from local unique modal targets and are not independent adjudicated diagnoses. "
        + CONDITIONAL,
        [
            "tables/RIVA-Net_confusion.csv",
            "tables/per_class_metrics.csv",
            "tables/group_class_intervals.csv",
        ],
    )

    # FIGURE 4: show calibration, descriptive ranking, and accepted errors together.
    fig, axes = plt.subplots(2, 2, figsize=(180 * MM, 140 * MM), layout="constrained")
    axes = axes.ravel()
    rel = []
    for filename, label, color in [
        ("RIVA-Net_oof.csv", "Before temperature scaling", ORANGE),
        ("RIVA-Net_calibrated.csv", "Development-fitted temperature scaling", BLUE),
    ]:
        f = pd.read_csv(repo / "data/predictions" / (filename + ".gz"))
        p = np.array([json.loads(t) for t in f.probabilities])
        y = np.array([CLASSES.index(c) for c in f.reference_target])
        conf = p.max(1)
        correct = p.argmax(1) == y
        bins = np.minimum((conf * 15).astype(int), 14)
        nr = []
        for j in range(15):
            mask = bins == j
            if mask.any():
                nr.append(
                    dict(
                        stage=label,
                        bin=j,
                        n=int(mask.sum()),
                        confidence=float(conf[mask].mean()),
                        accuracy=float(correct[mask].mean()),
                    )
                )
        dr = pd.DataFrame(nr)
        axes[0].plot(dr.confidence, dr.accuracy, "o-", ms=3, color=color, label=label)
        rel.extend(nr)
    axes[0].plot([0, 1], [0, 1], ls="--", c=GRAY, lw=0.7)
    axes[0].set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Mean predicted confidence",
        ylabel="Empirical accuracy",
    )
    axes[0].legend(loc="upper left", fontsize=6)
    panel(axes[0], "A", "Top-label reliability (15 bins)")
    grid(axes[0], "both")
    plotdata("Figure_4_reliability_bins", pd.DataFrame(rel))
    for method, label, c in [
        ("confidence", "1 − maximum probability", BLUE),
        ("entropy", "Predictive entropy", ORANGE),
        ("ensemble_mi", "Seed disagreement (MI)", TEAL),
    ]:
        q = load(f"risk_coverage_RIVA-Net_{method}.csv")
        axes[1].plot(q.coverage, q.risk, c=c, label=label)
    axes[1].set(
        xlim=(0, 1),
        ylim=(0, 0.65),
        xlabel="Retained coverage",
        ylabel="Error rate among retained cells",
    )
    axes[1].legend(fontsize=6, loc="upper left")
    panel(axes[1], "B", "Descriptive risk-coverage")
    grid(axes[1], "both")
    sel = (
        load("selective_per_class.csv")
        .query("model=='RIVA-Net' and method=='confidence'")
        .groupby("class")[["n", "accepted", "accepted_correct_exact"]]
        .sum()
        .loc[CLASSES]
    )
    sel["pooled_coverage"] = sel.accepted / sel.n
    sel["pooled_exact_accuracy_among_accepted"] = (
        sel.accepted_correct_exact / sel.accepted.replace(0, np.nan)
    )
    yy = np.arange(8)
    axes[2].barh(
        yy - 0.17,
        sel.pooled_coverage,
        height=0.3,
        color="#A9B9C4",
        label="Retained coverage",
    )
    axes[2].barh(
        yy + 0.17,
        sel.pooled_exact_accuracy_among_accepted,
        height=0.3,
        color=BLUE,
        label="Accuracy among retained",
    )
    axes[2].set(yticks=yy, yticklabels=CLASSES, xlim=(0, 1), xlabel="Fraction")
    axes[2].invert_yaxis()
    axes[2].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=False,
        fontsize=6,
    )
    panel(axes[2], "C", "Referral coverage and retained errors")
    grid(axes[2])
    plotdata("Figure_4_classwise_referral", sel.reset_index())
    uq = load("uncertainty_error_detection.csv")
    methods = ["confidence", "entropy", "ensemble_mi"]
    names = ["1 − max probability", "Entropy", "Seed MI"]
    for offset, model, col in [
        (-0.16, "RIVA-Net", ORANGE),
        (0, "RIVA-Net-plain", TEAL),
        (0.16, "PVTv2-B2", BLUE),
    ]:
        z = uq[uq.model.eq(model)].set_index("method").loc[methods]
        axes[3].scatter(np.arange(3) + offset, z.error_auroc, c=col, s=22, label=model)
    axes[3].axhline(0.5, c=GRAY, ls="--", lw=0.7)
    axes[3].set(
        xticks=range(3),
        xticklabels=names,
        ylim=(0.45, 0.85),
        ylabel="Error-detection AUROC",
    )
    axes[3].legend(loc="upper right", fontsize=6)
    panel(axes[3], "D", "Uncertainty ranks observed errors")
    grid(axes[3], "y")
    savefig(
        fig,
        "Figure_4",
        "Probability quality and cell-level selective prediction",
        "(A) Top-label reliability with 15 equal-width confidence bins, before/after already fitted fold-specific temperature scaling; empty bins are omitted and counts are supplied. Calibration is retrospectively reused, not independently fitted here. Panels B to D use probabilities BEFORE temperature scaling. (B) Descriptive pooled-test risk-coverage curves; thresholds along these curves are not development-selected operating points. (C) Reference-class coverage and exact accuracy among accepted cases, pooled over disjoint test folds using each fold’s development-fixed confidence threshold (80% development-coverage quantile). The two bars have different denominators; Table S7 gives counts. Retaining a class does not ensure correct classification. (D) Error-detection AUROC for three pipelines and uncertainty measures; the positive event is an incorrect exact-class prediction. Points are descriptive and have no resampling interval. MI denotes mutual information across seed predictions. Table S12 supplies all pipelines and AURC/AP. No clinical safety, workload or patient-level referral inference is made.",
        [
            "predictions/RIVA-Net_oof.csv",
            "predictions/RIVA-Net_calibrated.csv",
            "tables/risk_coverage_RIVA-Net_confidence.csv",
            "tables/risk_coverage_RIVA-Net_entropy.csv",
            "tables/risk_coverage_RIVA-Net_ensemble_mi.csv",
            "tables/selective_per_class.csv",
            "tables/uncertainty_error_detection.csv",
        ],
    )

    cases = load("xai_case_selection.csv")
    xsummary = load("xai_case_summary.csv")
    qx = load("quantitative_xai.csv")

    def xai_plate(df, key, supp=False):
        n = len(df)
        fig = plt.figure(figsize=(145 * MM, (21 * n + 24) * MM))
        gs = fig.add_gridspec(
            n,
            6,
            left=0.225,
            right=0.985,
            bottom=0.10 if n == 4 else 0.065,
            top=0.945,
            hspace=0.18,
            wspace=0.06,
        )
        titles = [
            "Standard input",
            "Context input",
            "IG: standard",
            "IG: context",
            "CAM: standard",
            "CAM: context",
        ]
        all_axes = []
        for i, r in enumerate(df.itertuples(index=False)):
            arr = np.load(SRC / "xai" / f"{r.cell_id}_raw_attributions.npz")
            images = []
            for branch, scale in enumerate(["standard", "context"]):
                image = Image.open(SRC / "crops" / f"{r.cell_id}_{scale}.png").convert(
                    "RGB"
                )
                if scale == "context":
                    image = image.resize((256, 256), Image.Resampling.BICUBIC)
                images.append(np.array(image))
            for j in range(6):
                ax = fig.add_subplot(gs[i, j])
                all_axes.append(ax)
                ax.axis("off")
                if i == 0:
                    ax.set_title(titles[j], fontsize=6.2, pad=7)
                if j < 2:
                    ax.imshow(images[j])
                elif j < 4:
                    a = arr[f"ig_branch_{j-2}"].sum(0)
                    scale = np.quantile(np.abs(a), 0.99) + 1e-12
                    ax.imshow(a / scale, cmap="RdBu_r", vmin=-1, vmax=1)
                else:
                    branch = j - 4
                    cam = arr[f"layercam_branch_{branch}"]
                    constant = np.ptp(cam) < 1e-8
                    limit = float(np.quantile(cam, 0.99))
                    limit = limit if limit > 0 else float(cam.max())
                    display_cam = (
                        np.zeros_like(cam)
                        if constant or limit <= 0
                        else np.clip(cam / limit, 0, 1)
                    )
                    overlay = matplotlib.colormaps["magma"](display_cam)[..., :3]
                    alpha = (0.55 * display_cam)[..., None]
                    ax.imshow((1 - alpha) * (images[branch] / 255.0) + alpha * overlay)
                    CAM_DISPLAY_RECORDS.append(
                        dict(
                            cell_id=r.cell_id,
                            branch=branch,
                            raw_min=float(cam.min()),
                            raw_max=float(cam.max()),
                            positive_99th_percentile=limit,
                            constant=bool(constant),
                            display_transform="clip(raw / raw p99, 0, 1); zero for constant maps",
                            max_overlay_alpha=0.55,
                        )
                    )
                    if np.ptp(cam) < 1e-8:
                        ax.text(
                            0.5,
                            0.03,
                            "constant map",
                            transform=ax.transAxes,
                            ha="center",
                            color="white",
                            fontsize=5,
                            bbox={"fc": "black", "alpha": 0.65, "pad": 1},
                        )
            y = (gs[i, 0].get_position(fig).y0 + gs[i, 0].get_position(fig).y1) / 2
            row = qx[qx.cell_id.eq(r.cell_id)].iloc[0]
            fig.text(
                0.013,
                y,
                f"Ref: {r.reference_target}\nPred: {row.explained_class}\n{r.cell_id}\nFold {r.fold}; seed 42",
                va="center",
                fontsize=6.7,
                color="#283F50",
            )
        cbar_y = 8 / (21 * n + 24)
        cbar_h = 0.8 / (21 * n + 24)
        cax = fig.add_axes([0.43, cbar_y, 0.28, cbar_h])
        cb = fig.colorbar(
            matplotlib.cm.ScalarMappable(norm=Normalize(-1, 1), cmap="RdBu_r"),
            cax=cax,
            orientation="horizontal",
            ticks=[-1, 0, 1],
        )
        cb.ax.tick_params(labelsize=6, pad=1)
        cb.set_label(
            "Signed IG / branch-specific 99th percentile", fontsize=6, labelpad=1
        )
        cax2 = fig.add_axes([0.81, cbar_y, 0.14, cbar_h])
        cb2 = fig.colorbar(
            matplotlib.cm.ScalarMappable(norm=Normalize(0, 1), cmap="magma"),
            cax=cax2,
            orientation="horizontal",
            ticks=[0, 1],
        )
        cb2.ax.tick_params(labelsize=6, pad=1)
        cb2.set_label("Relative LayerCAM", fontsize=6, labelpad=1)
        caption = "Saved matching-fold, seed-42 plain EMA model in FP32; this function differs from the final three-seed/TTA/prior-adjusted ensemble. Reference denotes the local unique modal target. IG is summed over channels and displayed with a separate absolute 99th-percentile scale for each branch/case, clipped to ±1; color intensity is therefore not quantitatively comparable across panels. Red/blue indicate positive/negative attribution to the explained predicted logit. Raw LayerCAM scores are unnormalized. Each nonconstant map is divided by its own raw 99th-percentile value and clipped to [0,1] for relative display; if that percentile is zero the positive maximum is used. Overlay opacity is 0.55 times the displayed score, so zero-score pixels remain transparent. Constant maps are labeled and receive no highlight. These separately normalized colors do not compare attribution magnitude between maps. Raw limits are recorded in plot_data/layercam_display_scales.json. The IG baseline is normalized zero (ImageNet-mean RGB). Crop images are unaltered saved inputs, with the context crop resized using the original bicubic preprocessing. All cases come from the predeclared 16-case sample; they are diagnostic illustrations, not a representative or expert-validated population study. Black borders are padding already present in the saved crop inputs. Physical scale bars are omitted because calibration of the exported model-input crops has not been independently verified."
        savefig(
            fig,
            key,
            (
                "Selected-case attribution illustrations"
                if not supp
                else "All selected "
                + ("correct" if df.selection_actual_correct.all() else "misclassified")
                + " XAI cases"
            ),
            caption,
            [
                "tables/xai_case_selection.csv",
                "tables/quantitative_xai.csv",
                "xai/*_raw_attributions.npz",
                "crops/*",
                "xai/protocol.json",
            ],
            supp=supp,
            combo=True,
        )

    # SUPPLEMENTARY FIGURES
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 88 * MM), layout="constrained")
    strata = load("reference_inclusion_strata.csv")
    st = strata.pivot(
        index="num_annotators", columns="majority_tied", values="cells"
    ).fillna(0)
    axes[0].bar(st.index, st.get(False, 0), color=BLUE, label="Retained unique mode")
    axes[0].bar(
        st.index,
        st.get(True, 0),
        bottom=st.get(False, 0),
        color=ORANGE,
        label="Excluded ties",
    )
    axes[0].set(
        xticks=[1, 2, 3, 4],
        xlabel="Number of annotators per local candidate",
        ylabel="Locally reconstructed candidates",
    )
    axes[0].legend()
    panel(axes[0], "A", "Multiplicity and inclusion")
    grid(axes[0], "y")
    ag = load("agreement_stratum_performance.csv").query("model=='RIVA-Net'")
    axes[1].bar(range(len(ag)), ag.accuracy, color=[BLUE, TEAL, ORANGE][: len(ag)])
    axes[1].set(
        xticks=range(len(ag)),
        xticklabels=[x.replace("_", "\n") for x in ag.stratum],
        ylabel="Exact modal-target accuracy",
        ylim=(0, 1),
    )
    panel(axes[1], "B", "Reference-stratum performance")
    grid(axes[1], "y")
    for i, r in enumerate(ag.itertuples()):
        axes[1].text(i, r.accuracy + 0.02, f"n={r.n:,}", ha="center", fontsize=7)
    savefig(
        fig,
        "Figure_S1",
        "Annotation multiplicity and reference strata",
        "(A) Retained unique-mode targets and excluded ties by number of annotators. (B) Final RIVA-Net accuracy within the saved reference strata. These strata have different cases and class distributions, so between-stratum differences do not isolate a causal effect of expert disagreement or establish an annotation-noise ceiling.",
        [
            "tables/reference_inclusion_strata.csv",
            "tables/agreement_stratum_performance.csv",
        ],
        supp=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 91 * MM), layout="constrained")
    curves = load("RIVA-Net_ROC_PR_coordinates.csv")
    for c, col in zip(CLASSES, COLORS):
        for ax, kind in zip(axes, ["ROC", "PR"]):
            d = curves[(curves["class"] == c) & (curves.curve == kind)]
            ax.plot(d.x, d.y, c=col, label=c)
    axes[0].plot([0, 1], [0, 1], "--", c=GRAY, lw=0.6)
    axes[0].set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axes[1].set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1))
    for ax, letter, title in zip(
        axes, "AB", ["One-versus-rest ROC", "One-versus-rest precision-recall"]
    ):
        panel(ax, letter, title)
        grid(ax, "both")
    axes[1].legend(ncol=2, fontsize=6.5, loc="upper right")
    savefig(
        fig,
        "Figure_S2",
        "Classwise discrimination curves",
        "One-versus-rest ROC and precision-recall coordinates for final RIVA-Net, pooled across held-out folds. Curves use local unique modal references. Class imbalance affects precision-recall interpretation, and pooled curves do not quantify training/model-selection uncertainty.",
        ["tables/RIVA-Net_ROC_PR_coordinates.csv"],
        supp=True,
    )

    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 94 * MM), layout="constrained")
    folds = load("fold_metrics.csv")
    seeds = load("seed_metrics.csv")
    chosen = ["RIVA-Net", "RIVA-Net-plain", "PVTv2-B2", "ConvNeXt-Tiny"]
    for m, c in zip(chosen, [ORANGE, TEAL, BLUE, PURPLE]):
        f = folds[folds.model.eq(m)]
        axes[0].plot(f.fold, f.macro_f1, "o-", ms=4, c=c, label=m)
        s = seeds[seeds.model.eq(m)]
        axes[1].plot(range(len(s)), s.macro_f1, "o", ms=4, c=c, label=m)
    axes[0].set(xticks=range(5), xlabel="Outer fold", ylabel="Macro-F1")
    axes[1].set(
        xticks=range(3),
        xticklabels=["42", "123", "2026"],
        xlabel="Random seed",
        ylabel="Macro-F1",
    )
    for ax, l, t in zip(
        axes,
        "AB",
        ["Fold-level ensemble performance", "Single-seed pooled performance"],
    ):
        panel(ax, l, t)
        grid(ax, "y")
    axes[0].legend(fontsize=6.5)
    savefig(
        fig,
        "Figure_S3",
        "Fold and seed variation",
        "(A) Fold-specific test macro-F1 for four selected pipelines. (B) Pooled out-of-fold macro-F1 for each saved seed separately. Seed-level scores are not scores of the three-seed probability ensemble. Folds are not independent repeated trials, and these descriptive trajectories are not confidence intervals.",
        ["tables/fold_metrics.csv", "tables/seed_metrics.csv"],
        supp=True,
    )

    fig, axes = plt.subplots(2, 2, figsize=(180 * MM, 125 * MM), layout="constrained")
    q = qx.copy()
    q["deletion_advantage"] = q.random_deletion_auc - q.deletion_auc
    q["insertion_advantage"] = q.insertion_auc - q.random_insertion_auc
    for ax, k, title, l in zip(
        axes.flat,
        [
            "deletion_advantage",
            "insertion_advantage",
            "layercam_noise_correlation",
            "layercam_randomized_head_correlation",
        ],
        [
            "Deletion advantage vs random ↑",
            "Insertion advantage vs random ↑",
            "LayerCAM noise correlation",
            "LayerCAM randomized-head correlation",
        ],
        "ABCD",
    ):
        for branch, col in [(0, BLUE), (1, ORANGE)]:
            d = q[q.branch.eq(branch)][k].dropna()
            offset = np.linspace(-0.12, 0.12, len(d))
            ax.scatter(branch + offset, d, c=col, s=14, alpha=0.8)
            ax.plot(
                [branch - 0.17, branch + 0.17], [d.median()] * 2, c="#1E3344", lw=1.6
            )
            ax.text(
                branch,
                1.02,
                f"n={len(d)}",
                ha="center",
                transform=ax.get_xaxis_transform(),
                fontsize=6.5,
            )
        ax.axhline(0, c=GRAY, lw=0.7, ls="--")
        ax.set(
            xticks=[0, 1],
            xticklabels=["Standard", "Context"],
            xlim=(-0.5, 1.5),
            ylabel=(
                "Probability-AUC difference"
                if "advantage" in k
                else "Pearson correlation"
            ),
        )
        panel(ax, l, title)
        grid(ax, "y")
    savefig(
        fig,
        "Figure_S5",
        "Selected-case explanation controls",
        "Each dot is one branch of one selected case; horizontal segments are descriptive medians. Deletion advantage is random-order AUC minus IG-order AUC; insertion advantage is IG-order AUC minus random-order AUC. Random controls average three orders per case. Positive values favor the attribution ranking under these interventions, which are not validated biological counterfactuals. Noise and randomized-head controls evaluate LayerCAM only; a comparison is undefined if either map is constant, and such correlations are omitted with finite n shown. Two of the 32 original maps are constant; noise/randomized counterparts can also be constant. Lower randomized-head correlation indicates greater change under this particular control; high noise correlation alone does not establish faithfulness. Branches are paired within 16 selected cases and are not 32 independent subjects.",
        ["tables/quantitative_xai.csv"],
        supp=True,
    )
    xai_plate(cases[cases.selection_actual_correct], "Figure_S6", True)
    xai_plate(cases[~cases.selection_actual_correct], "Figure_S7", True)

    trace = load("ig_convergence_trace.csv")
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 90 * MM), layout="constrained")
    for cell, g in trace.groupby("cell_id"):
        reference = cases.set_index("cell_id").loc[cell, "reference_target"]
        color = COLORS[CLASSES.index(reference)]
        axes[0].plot(g.nodes, g.relative_residual, "o-", ms=2, lw=0.8, color=color)
        finite = g[np.isfinite(g.successive_relative_l1)]
        axes[1].plot(
            finite.nodes, finite.successive_relative_l1, "o-", ms=2, lw=0.8, color=color
        )
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        grid(ax, "both")
        ax.set_xlabel("Gauss-Legendre nodes")
    axes[0].axhline(0.01, color=GRAY, ls="--")
    axes[1].axhline(0.05, color=GRAY, ls="--")
    axes[0].set_ylabel("Relative completeness residual")
    axes[1].set_ylabel("Successive relative L1 change")
    panel(axes[0], "A", "IG completeness across resolutions")
    panel(axes[1], "B", "Attribution stability")
    from matplotlib.lines import Line2D

    axes[0].legend(
        handles=[
            Line2D([], [], color=color, label=c) for c, color in zip(CLASSES, COLORS)
        ],
        ncol=2,
        fontsize=5,
        loc="lower left",
    )
    # Use the final supplementary IDs directly; these are not the historical ID map.
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(OUT / ("Figure_S7." + ext), dpi=300)
    (OUT / "Figure_S7_caption.txt").write_text(legends["S7"], encoding="utf-8")
    plt.close(fig)
    if analysis_dir is not None and (analysis_dir / "influence.csv").exists():
        influence = load("influence.csv")
        fold = influence[influence.unit == "fold"]
        group = influence[influence.unit == "group_id"]
        fold_values = fold.difference.to_numpy()
        group_values = group.difference.to_numpy()
        fold_ids = fold.omitted.astype(int)
    else:
        fold = load("leave_one_fold_out.csv")
        group = load("leave_one_group_out.csv")
        fold_values = (fold["RIVA-Net"] - fold["PVTv2-B2"]).to_numpy()
        group_values = group.remaining_delta_f1.to_numpy()
        fold_ids = fold.omitted_fold.to_numpy()
    difference = bench.loc["RIVA-Net", "macro_f1"] - bench.loc["PVTv2-B2", "macro_f1"]
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 88 * MM), layout="constrained")
    axes[0].scatter(fold_ids, fold_values, color=BLUE)
    axes[0].axhline(0, color=GRAY, lw=0.6)
    axes[1].hist(group_values, bins=22, color=BLUE, edgecolor="white")
    for ax in axes:
        (
            ax.axhline(difference, color=ORANGE, ls="--")
            if ax is axes[0]
            else ax.axvline(difference, color=ORANGE, ls="--")
        )
    axes[0].set(
        xlabel="Omitted outer fold", ylabel="Remaining pooled macro-F1 difference"
    )
    axes[1].set(
        xlabel="Remaining pooled macro-F1 difference", ylabel="Filename-group omissions"
    )
    panel(axes[0], "A", "Leave-one-fold-out influence")
    panel(axes[1], "B", "All 111 group omissions")
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(OUT / ("Figure_S8." + ext), dpi=300)
    (OUT / "Figure_S8_caption.txt").write_text(legends["S8"], encoding="utf-8")
    plt.close(fig)
    (OUT / "plot_data/layercam_display_scales.json").write_text(
        json.dumps(CAM_DISPLAY_RECORDS, indent=2), encoding="utf-8"
    )
    (OUT / "render_checks.json").write_text(
        json.dumps(
            {
                "checks": CHECKS,
                "no_training": True,
                "no_model_inference": True,
                "saved_arrays_only": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
