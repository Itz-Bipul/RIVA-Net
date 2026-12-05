"""Restore original analysis inputs in a separate workspace."""

from pathlib import Path
import argparse
import json
import gzip
import hashlib
import shutil

REPO = Path(__file__).resolve().parents[1]


def digest(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        while b := f.read(8 * 1024**2):
            h.update(b)
    return h.hexdigest()


def prepare(workspace, assets=None, images=None):
    workspace = Path(workspace).resolve()
    if (
        workspace == REPO
        or workspace.is_relative_to(REPO / "data")
        or workspace.is_relative_to(REPO / "results")
    ):
        raise ValueError("Use a new scratch workspace")
    workspace.mkdir(parents=True, exist_ok=True)
    marker = workspace / ".riva_reproduction_workspace"
    if any(workspace.iterdir()) and not marker.exists():
        raise ValueError(
            "Choose an empty directory, or an existing RIVA reproduction workspace"
        )
    marker.write_text(
        "Scratch workspace for fixed fitted models; never a training destination.\n"
    )
    index = json.loads((REPO / "config/legacy_input_manifest.json").read_text())
    for record in index["files"]:
        dest = (workspace / record["workspace_path"]).resolve()
        if not dest.is_relative_to(workspace):
            raise ValueError("Invalid manifest path")
        if dest.exists():
            if digest(dest) != record["sha256"]:
                raise ValueError("Existing workspace file differs: " + str(dest))
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(REPO / record["repo_path"], "rb") as src, dest.open("wb") as out:
            shutil.copyfileobj(src, out)
        if digest(dest) != record["sha256"]:
            raise ValueError("Decompressed input hash mismatch")
    dest = workspace / "02_Configuration/research_config.json"
    dest.parent.mkdir(exist_ok=True)
    shutil.copy2(REPO / "config/legacy_research_config.json", dest)
    dest = workspace / "01_Notebooks/14_Train_RIVANet.ipynb"
    dest.parent.mkdir(exist_ok=True)
    shutil.copy2(REPO / "archive/notebooks/14_Train_RIVANet.ipynb", dest)
    if assets is not None:
        weights = json.loads((REPO / "config/checkpoint_manifest.json").read_text())[
            "files"
        ]
        for row in weights:
            if row["model"] != "RIVA-Net":
                continue
            src = Path(assets) / row["asset"]
            if not src.exists() or src.stat().st_size != row["bytes"]:
                raise FileNotFoundError(str(src))
            dest = workspace / row["workspace_path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                shutil.copy2(src, dest)
            if digest(dest) != row["sha256"]:
                raise ValueError("Checkpoint hash mismatch: " + str(dest))
    if images is not None:
        import pandas as pd

        needed = set(
            pd.read_csv(REPO / "data/metadata/cell_manifest.csv").image_id.astype(str)
            + ".png"
        )
        found = {}
        for src in Path(images).rglob("*.png"):
            if src.name in needed:
                if src.name in found and digest(src) != digest(found[src.name]):
                    raise ValueError("Conflicting image basenames")
                found[src.name] = src
        if set(found) != needed:
            raise ValueError(
                f"Missing {len(needed-set(found))} required source patches"
            )
        target = workspace / "all_images"
        target.mkdir(exist_ok=True)
        for name, src in found.items():
            if not (target / name).exists():
                shutil.copy2(src, target / name)
    return workspace


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=Path, default=REPO / "outputs/legacy_workspace")
    p.add_argument("--assets-dir", type=Path)
    p.add_argument("--images-root", type=Path)
    a = p.parse_args()
    print(prepare(a.workspace, a.assets_dir, a.images_root))
