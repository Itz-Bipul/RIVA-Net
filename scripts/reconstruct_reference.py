"""Reconstruct local candidates from the original annotation marks."""

from pathlib import Path
import sys
import argparse
import json
from collections import Counter
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from rivanet_repro.reference import constrained_clusters

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--output", type=Path, default=REPO / "outputs/reconstructed_references.csv"
    )
    a = p.parse_args()
    raw = pd.read_csv(REPO / "data/metadata/raw_annotation_manifest.csv")
    old = pd.read_csv(REPO / "data/metadata/cell_manifest.csv").set_index("cell_id")
    rows = []
    for image, marks in raw.groupby("image_id", sort=True):
        for cluster in constrained_clusters(marks, 20.0):
            label_counts = Counter(x["label"] for x in cluster)
            largest = max(label_counts.values())
            modes = sorted(k for k, v in label_counts.items() if v == largest)
            cell = f"cell_{len(rows)+1:07d}"
            x = float(np.mean([r["x"] for r in cluster]))
            y = float(np.mean([r["y"] for r in cluster]))
            expected = old.loc[cell]
            label = modes[0] if len(modes) == 1 else ""
            if set(r["annotation_id"] for r in cluster) != set(
                json.loads(expected.annotation_ids)
            ):
                raise AssertionError("Membership mismatch: " + cell)
            if abs(x - expected.center_x) > 1e-8 or abs(y - expected.center_y) > 1e-8:
                raise AssertionError("Centroid mismatch: " + cell)
            if label != (
                "" if pd.isna(expected.majority_label) else expected.majority_label
            ):
                raise AssertionError("Unique-mode mismatch: " + cell)
            rows.append(
                dict(
                    cell_id=cell,
                    image_id=image,
                    center_x=x,
                    center_y=y,
                    unique_mode=label,
                    tied=len(modes) > 1,
                    annotations=len(cluster),
                )
            )
    result = pd.DataFrame(rows)
    assert len(result) == 16211 and int(result.tied.sum()) == 1345
    a.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(a.output, index=False)
    print(
        "PASS: 16,211 local candidates, 1,345 ties and 14,866 retained targets reproduced; not canonical-cell reconciliation."
    )
