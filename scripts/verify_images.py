"""Verify the 959 source patch bytes against the original image inventory."""

from pathlib import Path
import argparse
import csv
import hashlib
import json

REPO = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--images-root", required=True, type=Path)
    p.add_argument(
        "--report", type=Path, default=REPO / "outputs/image_verification.json"
    )
    a = p.parse_args()
    rows = list(
        csv.DictReader(
            (REPO / "data/metadata/image_inventory.csv").open(encoding="utf-8-sig")
        )
    )
    wanted = {r["filename"]: r for r in rows}
    found = {}
    for file in a.images_root.rglob("*.png"):
        if file.name in wanted:
            h = hashlib.sha256()
            with file.open("rb") as f:
                while b := f.read(8 * 1024**2):
                    h.update(b)
            if h.hexdigest() != wanted[file.name]["sha256"]:
                raise SystemExit("Image hash mismatch: " + file.name)
            found[file.name] = h.hexdigest()
    if set(found) != set(wanted):
        raise SystemExit(
            "Missing required source patches: " + str(len(set(wanted) - set(found)))
        )
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(
        json.dumps(
            dict(
                passed=True,
                images=len(found),
                sha256_matches=True,
                model_inference=False,
                training=False,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    print("PASS:", len(found), "source patch SHA-256 values matched")
