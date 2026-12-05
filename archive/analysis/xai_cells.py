# %% [markdown]
# ## 11. Load the exact saved architecture and reproduce checkpoint predictions
# Only the RIVANet class definition is extracted from notebook 14; no notebook training cells are executed. Checkpoints are loaded with weights_only=True, models stay in evaluation mode, and parameter gradients are disabled. Input gradients are used exclusively for explanations. All image paths resolve inside G:/Riva.

# %%
import torch
import timm
from torch import nn

torch.set_num_threads(4)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
check(DEVICE.type == "cuda", "CUDA available for bounded checkpoint/XAI analysis")
torch.set_float32_matmul_precision("highest")
BACKBONE = "convnext_tiny.fb_in22k_ft_in1k"
DROP_PATH = 0.1
HEAD_DROPOUT = 0.3
DEBUG = False
sourcepath = ROOT / "01_Notebooks/14_Train_RIVANet.ipynb"
INPUTS[sourcepath.relative_to(ROOT).as_posix()] = sha(sourcepath)
original_nb = json.loads(sourcepath.read_text(encoding="utf-8"))
source = "\n".join(
    "".join(c.get("source", []))
    for c in original_nb["cells"]
    if c["cell_type"] == "code"
)
tree = ast.parse(source)
classnode = next(
    n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RIVANet"
)
exec(
    compile(
        ast.Module(body=[classnode], type_ignores=[]),
        "exact_saved_RIVANet_class",
        "exec",
    )
)
CLASS_SOURCE_HASH = hashlib.sha256(ast.unparse(classnode).encode()).hexdigest()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
MODEL_CACHE = {}
CHECKPOINTS = {}
INFO_CACHE = {}


def checkpoint_path(fold, seed):
    return (
        ROOT
        / f"04_Training_Outputs/checkpoint_recovery_v1/checkpoints/RIVA-Net/fold_{fold}/seed_{seed}/best_model.pt"
    )


def load_core(fold, seed=42, cache=True):
    key = (int(fold), int(seed))
    path = checkpoint_path(*key)
    if cache and key in MODEL_CACHE:
        return MODEL_CACHE[key]
    if cache:
        MODEL_CACHE.clear()
        gc.collect()
        torch.cuda.empty_cache()
    cpkey = path.relative_to(ROOT).as_posix()
    if cpkey not in CHECKPOINTS:
        CHECKPOINTS[cpkey] = sha(path)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    m = RIVANet(pretrained=False)
    m.load_state_dict(state["model"], strict=True)
    m.to(DEVICE).eval()
    for parameter in m.parameters():
        parameter.requires_grad_(False)
    if cache:
        MODEL_CACHE[key] = m
    return m


def canonical_crop(row, scale, size):
    path = ROOT / f"Dataset/outputs/crops/cached_png/{scale}/{row.cell_id}.png"
    if path.exists():
        with Image.open(path) as im:
            return im.convert("RGB").copy()
    r = cellindex.loc[row.cell_id]
    path = ROOT / "all_images" / f"{r.image_id}.png"
    with Image.open(path) as im:
        im = im.convert("RGB")
        left = int(round(r.center_x - size / 2))
        top = int(round(r.center_y - size / 2))
        pad = (
            max(0, -left),
            max(0, -top),
            max(0, left + size - im.width),
            max(0, top + size - im.height),
        )
        im = ImageOps.expand(im, border=pad, fill=0)
        return im.crop(
            (left + pad[0], top + pad[1], left + pad[0] + size, top + pad[1] + size)
        )


def input_tensors(row):
    out = []
    images = []
    for scale, crop_size, res in [("standard", 224, 224), ("context", 320, 256)]:
        im = canonical_crop(row, scale, crop_size)
        if im.size != (res, res):
            im = im.resize((res, res), Image.Resampling.BICUBIC)
        a = np.asarray(im).copy()
        x = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(DEVICE).float() / 255
        out.append((x - MEAN) / STD)
        images.append(a)
    return out, images


def inference(model, inputs, tta=False):
    views = (
        [(k, flip) for k in range(4) for flip in [False, True]] if tta else [(0, False)]
    )
    acc = None
    with torch.inference_mode():
        for k, flip in views:
            xx = [torch.rot90(x, k, (2, 3)) for x in inputs]
            if flip:
                xx = [torch.flip(x, (3,)) for x in xx]
            with torch.autocast("cuda", dtype=torch.float16):
                z = model(*xx)
            q = z.float().softmax(1)
            acc = q if acc is None else acc + q
    p = (acc / len(views)).cpu().numpy().astype(float)
    return p / p.sum(1, keepdims=True)


def adjustment_info(fold, seed):
    key = (int(fold), int(seed))
    if key not in INFO_CACHE:
        path = checkpoint_path(*key).parent / "complete.json"
        INPUTS[path.relative_to(ROOT).as_posix()] = sha(path)
        info = json.loads(path.read_text(encoding="utf-8"))
        train_groups = splits[
            splits.outer_fold.eq(fold) & splits.role.eq("train")
        ].group_id
        f = valid[valid.group_id.isin(train_groups)]
        n = np.array([max(1, int(f.majority_label.eq(c).sum())) for c in CLASSES])
        INFO_CACHE[key] = (float(info["tau"]), np.log(n / n.sum()))
    return INFO_CACHE[key]


def prior_adjustment(p, fold, seed):
    tau, log_prior = adjustment_info(fold, seed)
    return softmax(np.log(np.clip(p, 1e-12, 1)) - tau * log_prior, axis=1)


def final_inference(row, inputs, models=None):
    probabilities = []
    for seed in SEEDS:
        model = models[seed] if models is not None else load_core(row.fold, seed)
        probabilities.append(
            prior_adjustment(inference(model, inputs, tta=True), row.fold, seed)
        )
    return np.mean(probabilities, axis=0)


plain42 = (
    RAW_TEST["RIVA-Net-plain"][RAW_TEST["RIVA-Net-plain"].seed.eq(42)]
    .copy()
    .reset_index(drop=True)
)
probe = plain42.iloc[0]
xx, _ = input_tensors(probe)
mm = load_core(probe.fold)
pp = inference(mm, xx)[0]
delta = float(abs(pp - np.asarray(json.loads(probe.probabilities))).max())
check(delta < 0.002, "saved checkpoint plain prediction reproduction probe")
environment.update(
    torch=torch.__version__,
    timm=timm.__version__,
    gpu=torch.cuda.get_device_name(0),
    cuda=torch.version.cuda,
    xai_precision="float32; saved prediction verification uses original AMP float16",
    class_source_sha256=CLASS_SOURCE_HASH,
)
save_json("provenance/environment.json", environment)
print(
    "Checkpoint prediction probe maximum probability discrepancy:",
    delta,
    "\nGPU:",
    environment["gpu"],
)

# %% [markdown]
# ## 11b. Isolate TTA and prior adjustment without training
# Per-seed prior adjustment is invertible on the saved positive probability vectors: recovered TTA probability is proportional to final probability times training_prior**tau. The recovered TTA outputs will also be checked against fresh inference on the XAI cases. The prior-only control uses the saved tau chosen on TTA validation predictions; it is not a separately retuned optimum.

# %%
raw_final = RAW_TEST["RIVA-Net"]
raw_plain = RAW_TEST["RIVA-Net-plain"]
recovered_tta = np.zeros((len(raw_final), K))
prior_plain = np.zeros((len(raw_plain), K))
for (fold, seed), idx in raw_final.groupby(["fold", "seed"]).groups.items():
    tau, lp = adjustment_info(fold, seed)
    recovered_tta[idx] = softmax(
        np.log(np.clip(prob(raw_final.loc[idx]), 1e-300, 1)) + tau * lp, axis=1
    )
for (fold, seed), idx in raw_plain.groupby(["fold", "seed"]).groups.items():
    prior_plain[idx] = prior_adjustment(prob(raw_plain.loc[idx]), fold, seed)
INFERENCE_VARIANTS = {
    "plain": OOF["RIVA-Net-plain"],
    "tta_only": ensemble(derive(raw_final, recovered_tta)),
    "prior_only_saved_tau": ensemble(derive(raw_plain, prior_plain)),
    "tta_plus_prior": OOF["RIVA-Net"],
}
variant_rows = []
variant_pairs = []
variant_cms = {}
for name, f in INFERENCE_VARIANTS.items():
    f = f.set_index("cell_id").loc[ref.cell_id].reset_index()
    INFERENCE_VARIANTS[name] = f
    p = prob(f)
    f.to_csv(
        OUT / "corrected_predictions" / f"inference_ablation_{name}.csv", index=False
    )
    variant_rows.append({"variant": name, **metrics(Y, p)})
    cm = np.zeros((G, K, K), int)
    np.add.at(cm, (GIX, Y, p.argmax(1)), 1)
    variant_cms[name] = cm
basecm = variant_cms["plain"]
baseboot = f1cm(np.einsum("bg,gij->bij", WEIGHTS, basecm))
for name, cm in variant_cms.items():
    if name == "plain":
        continue
    difference = float(f1cm(cm.sum(0)) - f1cm(basecm.sum(0)))
    bd = f1cm(np.einsum("bg,gij->bij", WEIGHTS, cm)) - baseboot
    change = np.einsum("bg,gij->bij", SWAPS, cm - basecm)
    null = f1cm(basecm.sum(0) + change) - f1cm(cm.sum(0) - change)
    variant_pairs.append(
        {
            "reference": name,
            "control": "plain",
            "difference": difference,
            "ci_low": np.quantile(bd, 0.025),
            "ci_high": np.quantile(bd, 0.975),
            "group_swap_p": (1 + np.sum(abs(null) >= abs(difference) - 1e-14))
            / (BOOT_DRAWS + 1),
        }
    )
variant_pairs = pd.DataFrame(variant_pairs)
variant_pairs["holm_p"] = holm(variant_pairs.group_swap_p)
export(variant_rows, "inference_only_ablation_metrics.csv", 4)
export(variant_pairs, "inference_only_ablation_inference.csv", 3)
save_json(
    "tables/inference_ablation_protocol.json",
    {
        "recovery": "softmax(log(saved final probabilities) + saved tau * log(training prior)) per fold and seed, before seed averaging",
        "prior_only_tau_policy": "saved strength chosen on TTA validation; not retuned for plain predictions",
        "weights": "same saved EMA models across all four variants",
        "architectural_ablation": False,
    },
)
status(
    "Inference-only ablations",
    "completed",
    "Four inference variants recovered/evaluated without training; recovered TTA probabilities are cross-checked during checkpoint reproduction.",
)

# %% [markdown]
# ## 12. Predeclared bounded XAI sample and quantitative evaluation
# Two cases per reference class are selected deterministically from the saved seed-42 held-out predictions, aiming for one correct and one error with distinct stored groups. This is an exploratory diagnostic sample, not a prevalence-representative population study.
# Explanations target the matching fold's single-seed plain EMA logits in float32. They do not explain the full three-seed/TTA/prior-adjusted decision. Integrated Gradients uses joint inputs, a normalized-zero (ImageNet-mean) baseline, adaptive Gauss-Legendre quadrature, completeness checks and successive attribution change. LayerCAM includes matched noise and randomized-head controls. Branch deletion/insertion is compared with three random orders; interventions are not clinically validated counterfactuals.

# %%
selected = []
used_groups = set()
selection_rng = np.random.default_rng(RNG_SEED)
for c in CLASSES:
    group = plain42[plain42.reference_target.eq(c)]
    for requested_correct in [True, False]:
        subset = group[
            group.prediction.eq(group.reference_target).eq(requested_correct)
        ]
        if subset.empty:
            subset = group[~group.cell_id.isin([x["cell_id"] for x in selected])]
        distinct = subset[~subset.group_id.isin(used_groups)]
        if len(distinct):
            subset = distinct
        r = subset.iloc[int(selection_rng.integers(len(subset)))].to_dict()
        r["requested_correct"] = requested_correct
        r["selection_actual_correct"] = r["prediction"] == r["reference_target"]
        selected.append(r)
        used_groups.add(r["group_id"])
selection = pd.DataFrame(selected)
for fold in set(range(5)) - set(selection.fold):
    subset = plain42[plain42.fold.eq(fold) & ~plain42.group_id.isin(used_groups)]
    if len(subset):
        r = subset.iloc[int(selection_rng.integers(len(subset)))].to_dict()
        r.update(
            requested_correct=None,
            selection_actual_correct=r["prediction"] == r["reference_target"],
        )
        selected.append(r)
        used_groups.add(r["group_id"])
selection = export(selected, "xai_case_selection.csv", 20)
XAI_PROTOCOL = {
    "sample_seed": RNG_SEED,
    "n_cases": len(selection),
    "groups": selection.group_id.nunique(),
    "folds": sorted(selection.fold.unique().tolist()),
    "model_seed": 42,
    "explained_function": "single-seed, matching-fold plain EMA logits in float32",
    "methods": [
        "joint Integrated Gradients",
        "LayerCAM",
        "branch occlusion sensitivity",
    ],
    "ig_nodes": [32, 64, 128, 256, 512, 1024],
    "ig_abs_completeness_tolerance": 0.002,
    "ig_relative_completeness_tolerance": 0.01,
    "ig_successive_relative_l1_tolerance": 0.05,
    "ig_batch_size": 8,
    "random_head_control": "LayerCAM only; head randomized in memory then restored; checkpoint untouched",
    "deletion_insertion_steps": 8,
    "random_orders": 3,
    "no_model_training": True,
    "classification_unit": "unique modal annotation; supplied cell center",
    "class_source_sha256": CLASS_SOURCE_HASH,
    "manifest_sha256": CFG["manifest_sha256"],
    "split_sha256": CFG["split_sha256"],
    "plain_predictions_sha256": INPUTS[
        (
            prediction_root("RIVA-Net-plain")
            / "predictions/RIVA-Net-plain_test_predictions.csv"
        )
        .relative_to(ROOT)
        .as_posix()
    ],
}
save_json("xai/protocol.json", XAI_PROTOCOL)
XAI_PROTOCOL_HASH = hashlib.sha256(
    json.dumps(XAI_PROTOCOL, sort_keys=True).encode()
).hexdigest()


def joint_ig(model, inputs, target):
    with torch.no_grad():
        delta = float(
            (
                model(*inputs)[0, target]
                - model(*[torch.zeros_like(x) for x in inputs])[0, target]
            ).item()
        )
    trace = []
    previous = None
    converged = False
    for nodes in XAI_PROTOCOL["ig_nodes"]:
        alphas, weights = np.polynomial.legendre.leggauss(nodes)
        alphas = (alphas + 1) / 2
        weights = weights / 2
        accum = [torch.zeros_like(x, dtype=torch.float64) for x in inputs]
        for start in range(0, nodes, XAI_PROTOCOL["ig_batch_size"]):
            aa = torch.tensor(
                alphas[start : start + 8], device=DEVICE, dtype=torch.float32
            ).view(-1, 1, 1, 1)
            ww = torch.tensor(
                weights[start : start + 8], device=DEVICE, dtype=torch.float64
            ).view(-1, 1, 1, 1)
            xx = [(aa * x).detach().requires_grad_(True) for x in inputs]
            z = model(*xx)[:, target].sum()
            grads = torch.autograd.grad(z, xx)
            for i, g in enumerate(grads):
                accum[i] += (g.double() * ww).sum(0, keepdim=True)
            del xx, z, grads
        arrays = [
            (x.double() * a).detach().cpu().numpy()[0] for x, a in zip(inputs, accum)
        ]
        attr_sum = sum(a.sum(dtype=np.float64) for a in arrays)
        residual = delta - attr_sum
        change = (
            (
                sum(np.abs(a - b).sum() for a, b in zip(arrays, previous))
                / max(sum(np.abs(a).sum() for a in arrays), 1e-12)
            )
            if previous is not None
            else np.nan
        )
        completeness = abs(residual) <= max(
            XAI_PROTOCOL["ig_abs_completeness_tolerance"],
            XAI_PROTOCOL["ig_relative_completeness_tolerance"] * abs(delta),
        )
        converged = bool(
            completeness
            and np.isfinite(change)
            and change <= XAI_PROTOCOL["ig_successive_relative_l1_tolerance"]
        )
        trace.append(
            {
                "nodes": nodes,
                "logit_difference": delta,
                "attribution_sum": attr_sum,
                "residual": residual,
                "relative_residual": abs(residual) / max(abs(delta), 1e-12),
                "successive_relative_l1": change,
                "completeness_pass": bool(completeness),
                "converged": converged,
            }
        )
        if converged:
            break
        previous = arrays
    return [a.astype(np.float32) for a in arrays], trace


def layer_cam(model, inputs, target):
    activations = []
    handle = model.encoder.stages[-1].register_forward_hook(
        lambda module, args, output: activations.append(output)
    )
    try:
        xx = [x.detach().requires_grad_(True) for x in inputs]
        score = model(*xx)[0, target]
        grads = torch.autograd.grad(score, activations)
        result = []
        for a, g, x in zip(activations, grads, xx):
            rawmap = torch.relu((torch.relu(g) * a).sum(1, keepdim=True))
            rawmap = torch.nn.functional.interpolate(
                rawmap, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
            result.append(rawmap.detach().cpu().numpy()[0, 0])
        return result
    finally:
        handle.remove()


def correlation(a, b):
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else np.nan


def probabilities_float32(model, inputs):
    with torch.no_grad():
        return model(*inputs).softmax(1).detach().cpu().numpy()


def perturb_curve(model, inputs, target, attr, branch, order=None):
    importance = np.abs(attr).sum(0) if attr.ndim == 3 else np.abs(attr)
    h, w = importance.shape
    order = np.argsort(-importance.ravel(), kind="stable") if order is None else order
    fractions = np.linspace(0, 1, 9)
    deletion = []
    insertion = []
    for frac in fractions:
        mask = torch.zeros(h * w, device=DEVICE)
        idx = torch.as_tensor(order[: int(round(frac * h * w))].copy(), device=DEVICE)
        mask[idx] = 1
        mask = mask.reshape(1, 1, h, w)
        a = list(inputs)
        b = list(inputs)
        a[branch] = inputs[branch] * (1 - mask)
        b[branch] = inputs[branch] * mask
        deletion.append(float(probabilities_float32(model, a)[0, target]))
        insertion.append(float(probabilities_float32(model, b)[0, target]))
    return fractions, np.array(deletion), np.array(insertion)


def occlusion_map(model, inputs, target, branch):
    h, w = inputs[branch].shape[-2:]
    result = np.zeros((h, w))
    base = float(probabilities_float32(model, inputs)[0, target])
    for ys in np.array_split(np.arange(h), 4):
        for xs in np.array_split(np.arange(w), 4):
            xx = [x.clone() for x in inputs]
            xx[branch][:, :, ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1] = 0
            result[np.ix_(ys, xs)] = base - float(
                probabilities_float32(model, xx)[0, target]
            )
    return result


verification_rows = []
xai_rows = []
case_summaries = []
all_ig_traces = []
for index, row in enumerate(selection.itertuples(index=False), 1):
    began = time.time()
    path = OUT / "xai" / f"{row.cell_id}_completed.json"
    checkpoint_hashes = {}
    for seed in SEEDS:
        cp = checkpoint_path(row.fold, seed)
        key = cp.relative_to(ROOT).as_posix()
        if key not in CHECKPOINTS:
            CHECKPOINTS[key] = sha(cp)
        checkpoint_hashes[str(seed)] = CHECKPOINTS[key]
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if (
            saved.get("protocol_sha256") == XAI_PROTOCOL_HASH
            and saved.get("checkpoint_hashes") == checkpoint_hashes
        ):
            xai_rows += saved["branch_rows"]
            verification_rows += saved["verification"]
            case_summaries.append(saved["case_summary"])
            all_ig_traces += saved["ig_trace"]
            print("Reused validated completed XAI case", row.cell_id, flush=True)
            continue
    inputs, images = input_tensors(row)
    finalp = final_inference(row, inputs)[0]
    expected_final = P["RIVA-Net"][ref.cell_id.eq(row.cell_id).to_numpy()][0]
    final_error = float(abs(finalp - expected_final).max())
    check(final_error < 0.003, f"full final-pipeline reproduction {row.cell_id}")
    model = load_core(row.fold, 42)
    amp = inference(model, inputs)[0]
    expected_plain = np.asarray(json.loads(row.probabilities))
    plain_error = float(abs(amp - expected_plain).max())
    check(plain_error < 0.002, f"plain checkpoint reproduction {row.cell_id}")
    fresh_tta = inference(model, inputs, tta=True)[0]
    saved_final_seed = RAW_TEST["RIVA-Net"]
    sf = saved_final_seed[
        saved_final_seed.seed.eq(42) & saved_final_seed.cell_id.eq(row.cell_id)
    ]
    tau, lp = adjustment_info(row.fold, 42)
    inverse_tta = softmax(np.log(prob(sf)[0]) + tau * lp)
    tta_error = float(abs(fresh_tta - inverse_tta).max())
    check(tta_error < 0.003, f"inverse-adjustment TTA reconstruction {row.cell_id}")
    fp32 = probabilities_float32(model, inputs)[0]
    target = int(fp32.argmax())
    attrs, trace = joint_ig(model, inputs, target)
    cams = layer_cam(model, inputs, target)
    with torch.no_grad():
        gate_raw = []
        hook = model.gate.register_forward_hook(
            lambda module, args, output: gate_raw.append(output.detach().cpu())
        )
        model(*inputs)
        hook.remove()
        gate = float(gate_raw[0].sigmoid().item())
    weight = model.head.weight.detach().clone()
    bias = model.head.bias.detach().clone()
    try:
        gen = torch.Generator(device="cpu").manual_seed(RNG_SEED)
        with torch.no_grad():
            model.head.weight.copy_(
                torch.randn(weight.shape, generator=gen).to(DEVICE) * weight.std()
            )
            model.head.bias.zero_()
        random_cams = layer_cam(model, inputs, target)
    finally:
        with torch.no_grad():
            model.head.weight.copy_(weight)
            model.head.bias.copy_(bias)
    check(
        torch.equal(model.head.weight, weight) and torch.equal(model.head.bias, bias),
        f"head restored after randomization {row.cell_id}",
    )
    gen = torch.Generator(device="cpu").manual_seed(RNG_SEED)
    noisy = [x + torch.randn(x.shape, generator=gen).to(DEVICE) * 0.01 for x in inputs]
    noise_cams = layer_cam(model, noisy, target)
    rows = []
    stored_arrays = {}
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for branch in range(2):
        attr = attrs[branch]
        occ = occlusion_map(model, inputs, target, branch)
        fractions, deletion, insertion = perturb_curve(
            model, inputs, target, attr, branch
        )
        controls = []
        for repetition in range(3):
            order = np.random.default_rng(RNG_SEED + repetition).permutation(
                attr.shape[-2] * attr.shape[-1]
            )
            _, rd, ri = perturb_curve(model, inputs, target, attr, branch, order)
            controls.append((rd, ri))
        random_deletion = np.mean([a[0] for a in controls], 0)
        random_insertion = np.mean([a[1] for a in controls], 0)
        record = {
            "cell_id": row.cell_id,
            "group_id": row.group_id,
            "fold": int(row.fold),
            "seed": 42,
            "reference_class": row.reference_target,
            "explained_class": CLASSES[target],
            "branch": branch,
            "gate": gate,
            "deletion_auc": float(np.trapezoid(deletion, fractions)),
            "insertion_auc": float(np.trapezoid(insertion, fractions)),
            "random_deletion_auc": float(np.trapezoid(random_deletion, fractions)),
            "random_insertion_auc": float(np.trapezoid(random_insertion, fractions)),
            "layercam_noise_correlation": correlation(cams[branch], noise_cams[branch]),
            "layercam_randomized_head_correlation": correlation(
                cams[branch], random_cams[branch]
            ),
            "ig_nodes": trace[-1]["nodes"],
            "ig_converged": trace[-1]["converged"],
            "ig_completeness_pass": trace[-1]["completeness_pass"],
            "joint_logit_difference": trace[-1]["logit_difference"],
            "joint_attribution_sum": trace[-1]["attribution_sum"],
            "joint_residual": trace[-1]["residual"],
            "joint_relative_residual": trace[-1]["relative_residual"],
            "ig_successive_relative_l1": trace[-1]["successive_relative_l1"],
            "explained_function": "single-seed matching-fold plain EMA float32 logits",
        }
        rows.append(record)
        stored_arrays.update(
            {
                f"ig_branch_{branch}": attr,
                f"layercam_branch_{branch}": cams[branch],
                f"occlusion_branch_{branch}": occ,
                f"fractions_{branch}": fractions,
                f"deletion_{branch}": deletion,
                f"insertion_{branch}": insertion,
                f"random_deletion_{branch}": random_deletion,
                f"random_insertion_{branch}": random_insertion,
            }
        )
        axes[branch, 0].imshow(images[branch])
        axes[branch, 0].set_title(["Standard crop", "Context crop"][branch])
        signed = attr.sum(0)
        scale = np.quantile(abs(signed), 0.99) + 1e-12
        axes[branch, 1].imshow(
            np.clip(signed / scale, -1, 1), cmap="coolwarm", vmin=-1, vmax=1
        )
        axes[branch, 1].set_title("Signed IG (display scale)")
        axes[branch, 2].imshow(images[branch])
        axes[branch, 2].imshow(cams[branch], cmap="jet", alpha=0.4)
        axes[branch, 2].set_title("LayerCAM")
        axes[branch, 3].imshow(occ, cmap="coolwarm")
        axes[branch, 3].set_title("Coarse occlusion sensitivity")
        axes[branch, 4].plot(fractions, deletion, label="IG deletion")
        axes[branch, 4].plot(fractions, random_deletion, "--", label="Random deletion")
        axes[branch, 4].plot(fractions, insertion, label="IG insertion")
        axes[branch, 4].plot(
            fractions, random_insertion, "--", label="Random insertion"
        )
        axes[branch, 4].set(ylim=(0, 1), xlabel="Branch fraction changed")
        axes[branch, 4].legend(fontsize=6)
        for ax in axes[branch, :4]:
            ax.axis("off")
    fig.suptitle(
        f'{row.cell_id} | reference {row.reference_target} | explained {CLASSES[target]} | fold {row.fold}, seed 42 | IG converged={trace[-1]["converged"]}',
        fontsize=11,
    )
    fig.tight_layout()
    figure(fig, f"xai_{row.cell_id}")
    np.savez_compressed(
        OUT / "xai" / f"{row.cell_id}_raw_attributions.npz", **stored_arrays
    )
    verification = [
        {
            "cell_id": row.cell_id,
            "fold": int(row.fold),
            "plain_amp_max_probability_error": plain_error,
            "full_final_pipeline_max_probability_error": final_error,
            "recovered_tta_max_probability_error": tta_error,
            "fp32_vs_saved_amp_max_probability_difference": float(
                abs(fp32 - expected_plain).max()
            ),
            "fp32_explained_class": CLASSES[target],
            "saved_plain_class": row.prediction,
        }
    ]
    summary = {
        "cell_id": row.cell_id,
        "group_id": row.group_id,
        "fold": int(row.fold),
        "reference_class": row.reference_target,
        "ig_converged": trace[-1]["converged"],
        "ig_nodes": trace[-1]["nodes"],
        "relative_completeness_residual": trace[-1]["relative_residual"],
        "gate": gate,
        "seconds": time.time() - began,
    }
    traces = [{"cell_id": row.cell_id, **t} for t in trace]
    save_json(
        f"xai/{row.cell_id}_completed.json",
        {
            "protocol_sha256": XAI_PROTOCOL_HASH,
            "branch_rows": rows,
            "verification": verification,
            "case_summary": summary,
            "ig_trace": traces,
            "checkpoint_hashes": checkpoint_hashes,
        },
    )
    xai_rows += rows
    verification_rows += verification
    case_summaries.append(summary)
    all_ig_traces += traces
    save_json(
        "progress/xai.json",
        {
            "completed": index,
            "planned": len(selection),
            "last_cell": row.cell_id,
            "last_seconds": summary["seconds"],
            "last_ig_nodes": summary["ig_nodes"],
            "last_converged": summary["ig_converged"],
        },
    )
    print(
        f'XAI {index}/{len(selection)} {row.cell_id} nodes={summary["ig_nodes"]} converged={summary["ig_converged"]} seconds={summary["seconds"]:.1f}',
        flush=True,
    )
    del model, inputs, attrs, cams, random_cams, noise_cams, weight, bias
    gc.collect()
    torch.cuda.empty_cache()
export(xai_rows, "quantitative_xai.csv", 32)
export(verification_rows, "checkpoint_prediction_reproduction.csv", 20)
export(case_summaries, "xai_case_summary.csv", 20)
export(all_ig_traces, "ig_convergence_trace.csv")
status(
    "Bounded XAI",
    "completed with explicit convergence flags",
    f'{len(case_summaries)} unique cases; {len(xai_rows)} branch rows; {sum(r["ig_converged"] for r in case_summaries)} cases met both predefined convergence checks. Plain EMA components only.',
)

# %% [markdown]
# ## 13. Excluded-tie inference, without inventing a hard reference
# The matching held-out fold's seed-42 plain EMA model is applied to all tied candidates. Scores measure compatibility with observed votes, not diagnostic accuracy against an independent reference. No targets or model weights are learned.

# %%
tie_rows = []
if RUN_TIE_INFERENCE:
    groupfold = splits[splits.role.eq("test")].set_index("group_id").outer_fold
    tied = cells[cells.majority_tied].copy()
    tied["fold"] = tied.group_id.map(groupfold)
    for fold, part in tied.groupby("fold"):
        model = load_core(fold, 42)
        records = list(part.itertuples(index=False))
        for start in range(0, len(records), 16):
            batch = records[start : start + 16]
            xx = [input_tensors(r)[0] for r in batch]
            inputs = [torch.cat([x[j] for x in xx]) for j in range(2)]
            p = inference(model, inputs)
            for row, q in zip(batch, p):
                votes = np.asarray(json.loads(row.soft_label_vector))
                tops = votes == votes.max()
                guess = int(q.argmax())
                tie_rows.append(
                    {
                        "cell_id": row.cell_id,
                        "group_id": row.group_id,
                        "fold": int(fold),
                        "seed": 42,
                        "prediction": CLASSES[guess],
                        "probabilities": json.dumps(q.tolist()),
                        "confidence": float(q.max()),
                        "predictive_entropy": float(entropy(q)),
                        "observed_vote_entropy": float(entropy(votes)),
                        "top_vote_compatible": bool(tops[guess]),
                        "expected_vote_probability": float(np.dot(votes, q)),
                        "vote_distribution_cross_entropy": float(
                            -np.dot(votes, np.log(np.clip(q, 1e-15, 1)))
                        ),
                        "reference_status": "tied observed annotations; no hard ground truth",
                    }
                )
        save_json(
            "progress/ties.json",
            {
                "completed_fold": int(fold),
                "completed_cells": len(tie_rows),
                "planned_cells": len(tied),
            },
        )
        print("Tie inference fold", fold, "cumulative cells", len(tie_rows), flush=True)
    tie_results = export(tie_rows, "excluded_tie_plain_seed42_predictions.csv")
    save_json(
        "tables/excluded_tie_summary.json",
        {
            "n": len(tie_results),
            "groups": tie_results.group_id.nunique(),
            "mean_entropy": tie_results.predictive_entropy.mean(),
            "mean_vote_cross_entropy": tie_results.vote_distribution_cross_entropy.mean(),
            "top_vote_compatibility": tie_results.top_vote_compatible.mean(),
            "interpretation": "Compatibility with tied votes, not clinical accuracy or independent reference validation.",
        },
    )
    status(
        "Excluded-tie inference",
        "completed",
        f"{len(tie_results)} tied candidates evaluated by matching held-out fold seed-42 plain model; no hard-label accuracy claimed.",
    )

# %% [markdown]
# ## 14. Measure complete inference cost
# Timing uses already loaded fold-0 models and the saved per-seed prior-adjustment settings. The full pipeline includes crop loading, resizing/normalization, transfer, all three seeds, eight TTA views and probability adjustment/averaging. Checkpoint loading is excluded from warm timing and is stated explicitly. No deployment-model selection is implied by choosing fold 0 for measurement.

# %%
MODEL_CACHE.clear()
gc.collect()
torch.cuda.empty_cache()
resident = {seed: load_core(0, seed, cache=False) for seed in SEEDS}
timing_row = plain42[plain42.fold.eq(0)].iloc[0]
for _ in range(3):
    xx, _ = input_tensors(timing_row)
    final_inference(timing_row, xx, resident)
timing = []
for variant in ["plain_seed42", "full_three_seed_eight_tta"]:
    torch.cuda.reset_peak_memory_stats()
    measurements = []
    for repetition in range(20):
        torch.cuda.synchronize()
        began = time.perf_counter()
        xx, _ = input_tensors(timing_row)
        if variant == "plain_seed42":
            q = inference(resident[42], xx)
        else:
            q = final_inference(timing_row, xx, resident)
        torch.cuda.synchronize()
        measurements.append((time.perf_counter() - began) * 1000)
    timing.append(
        {
            "pipeline": variant,
            "fold": 0,
            "batch_size": 1,
            "repetitions": 20,
            "median_ms": np.median(measurements),
            "p95_ms": np.quantile(measurements, 0.95),
            "mean_ms": np.mean(measurements),
            "gpu": torch.cuda.get_device_name(0),
            "precision": "original autocast float16",
            "includes": "crop I/O, preprocessing, transfer, model evaluation, TTA/adjustment/averaging as applicable",
            "excludes": "checkpoint loading; training; slide detection/aggregation",
            "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(),
            "models_resident": 3,
            "model_evaluations_per_cell": 1 if variant == "plain_seed42" else 24,
            "encoder_calls_per_cell": 2 if variant == "plain_seed42" else 48,
        }
    )
export(timing, "measured_inference_efficiency.csv", 2)
del resident
gc.collect()
torch.cuda.empty_cache()
status(
    "Full pipeline efficiency",
    "completed",
    "Measured 20 repetitions after warmup for plain and exact three-seed/eight-view inference including crop preprocessing; checkpoint loading excluded.",
)
