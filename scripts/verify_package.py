"""Check repository files and optional checkpoints against their hashes."""

from pathlib import Path
import json
import argparse
import hashlib

REPO = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(8 * 1024**2):
            h.update(block)
    return h.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--assets-dir", type=Path)
    p.add_argument("--model")
    a = p.parse_args()
    checked = 0
    records = json.loads((REPO / "provenance/package_manifest.json").read_text())[
        "files"
    ]
    for row in records:
        target = REPO / row["path"]
        if (
            not target.exists()
            or target.stat().st_size != row["bytes"]
            or digest(target) != row["sha256"]
        ):
            raise SystemExit("Package file mismatch: " + row["path"])
        checked += 1
    if a.assets_dir:
        rows = json.loads((REPO / "config/checkpoint_manifest.json").read_text())[
            "files"
        ]
        for row in rows:
            if a.model and row["model"] != a.model:
                continue
            target = a.assets_dir / row["asset"]
            if (
                not target.exists()
                or target.stat().st_size != row["bytes"]
                or digest(target) != row["sha256"]
            ):
                raise SystemExit("Checkpoint mismatch: " + row["asset"])
            checked += 1
            print("Verified", row["asset"], flush=True)
    print(f"PASS: {checked} files checked; no models loaded")
