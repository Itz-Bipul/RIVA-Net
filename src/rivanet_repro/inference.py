"""Run optional inference with fitted RIVA-Net checkpoints."""

from pathlib import Path
import contextlib
import json
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from .metrics import CLASSES, SEEDS, softmax


def crop(image, x, y, size):
    left = int(round(x - size / 2))
    top = int(round(y - size / 2))
    padding = (
        max(0, -left),
        max(0, -top),
        max(0, left + size - image.width),
        max(0, top + size - image.height),
    )
    im = ImageOps.expand(image, border=padding, fill=0)
    return im.crop(
        (
            left + padding[0],
            top + padding[1],
            left + padding[0] + size,
            top + padding[1] + size,
        )
    )


def predict_cell(
    repo,
    cell_id,
    images_root,
    assets_dir,
    mode="full",
    seed=42,
    temperature=False,
    device=None,
):
    import torch
    from .model import RIVANet

    repo = Path(repo)
    assets_dir = Path(assets_dir)
    if mode not in ["full", "plain", "plain-seed"]:
        raise ValueError(mode)
    if temperature and mode == "plain-seed":
        raise ValueError(
            "Saved temperatures describe three-seed ensembles, not a single model"
        )
    cells = pd.read_csv(repo / "data/metadata/cell_manifest.csv").set_index("cell_id")
    row = cells.loc[cell_id]
    split = pd.read_csv(repo / "data/metadata/cv_splits.csv")
    folds = split[
        (split.group_id == row.group_id) & (split.role == "test")
    ].outer_fold.unique()
    if len(folds) != 1:
        raise ValueError(
            "Expected exactly one held-out fold for the stored filename group"
        )
    fold = int(folds[0])
    paths = list(Path(images_root).rglob(str(row.image_id) + ".png"))
    if len(paths) != 1:
        raise ValueError(
            f"Expected one raw patch named {row.image_id}.png, found {len(paths)}"
        )
    im = Image.open(paths[0]).convert("RGB")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    inputs = []
    for size, res in [(224, 224), (320, 256)]:
        view = crop(im, row.center_x, row.center_y, size)
        if view.size != (res, res):
            view = view.resize((res, res), Image.Resampling.BICUBIC)
        x = (
            torch.from_numpy(np.asarray(view).copy())
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device)
            .float()
            / 255
        )
        inputs.append((x - mean) / std)
    params = json.loads((repo / "data/calibration/prior_parameters.json").read_text())
    members = []
    for s in ([seed] if mode == "plain-seed" else SEEDS):
        filename = f"weights--RIVA-Net--fold-{fold}--seed-{s}.pt"
        path = assets_dir / filename
        if not path.exists():
            raise FileNotFoundError(
                f"{filename}: fetch the matching release asset first"
            )
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        model = RIVANet(pretrained=False).to(device).eval()
        model.load_state_dict(state["model"], strict=True)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        views = (
            [(k, f) for k in range(4) for f in [False, True]]
            if mode == "full"
            else [(0, False)]
        )
        acc = []
        with torch.inference_mode():
            for k, flip in views:
                xx = [torch.rot90(x, k, (2, 3)) for x in inputs]
                if flip:
                    xx = [torch.flip(x, (3,)) for x in xx]
                context = (
                    torch.autocast("cuda", dtype=torch.float16)
                    if device.type == "cuda"
                    else contextlib.nullcontext()
                )
                with context:
                    z = model(*xx)
                acc.append(z.float().softmax(1))
        q = torch.stack(acc).mean(0).cpu().numpy()[0].astype(float)
        q /= q.sum()
        if mode == "full":
            values = params[f"{fold}:{s}"]
            q = softmax(
                np.log(np.clip(q, 1e-12, 1))
                - values["tau"] * np.log(values["training_prior"])
            )
        members.append(q)
        del model, state
    p = np.mean(members, axis=0)
    if temperature:
        key = "RIVA-Net" if mode == "full" else "RIVA-Net-plain"
        temps = pd.read_csv(repo / "data/calibration/temperatures.csv")
        t = float(temps[temps.model.eq(key) & temps.fold.eq(fold)].temperature.iloc[0])
        p = softmax(np.log(np.clip(p, 1e-15, 1)) / t)
    return dict(
        cell_id=cell_id,
        fold=fold,
        mode=mode,
        seeds=[seed] if mode == "plain-seed" else SEEDS,
        temperature_scaled=temperature,
        reference=str(row.majority_label),
        prediction=CLASSES[int(p.argmax())],
        probabilities=dict(zip(CLASSES, map(float, p))),
        device=str(device),
        note="Conditional supplied-center cell classification; CPU FP32 may differ from archived CUDA AMP probabilities.",
    )
