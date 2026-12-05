"""Download selected immutable GitHub Release assets and verify their SHA-256."""

from pathlib import Path
import argparse
import json
import hashlib
import urllib.request
import re

REPO = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(8 * 1024**2):
            h.update(b)
    return h.hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="RIVA-Net")
    p.add_argument("--all", action="store_true")
    p.add_argument("--fold", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--destination", type=Path, default=REPO / "checkpoints")
    p.add_argument("--repository-url")
    a = p.parse_args()
    cfg = json.loads((REPO / "config/release.json").read_text())
    url = a.repository_url or cfg["repository_url"]
    if not re.fullmatch(r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/?", url):
        raise SystemExit(
            "Set the real GitHub URL with scripts/configure_repository.py or --repository-url"
        )
    a.destination.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((REPO / "config/checkpoint_manifest.json").read_text())
    for row in manifest["files"]:
        if not a.all and row["model"] != a.model:
            continue
        if a.fold is not None and row["fold"] != a.fold:
            continue
        if a.seed is not None and row["seed"] != a.seed:
            continue
        target = a.destination / row["asset"]
        if (
            target.exists()
            and target.stat().st_size == row["bytes"]
            and digest(target) == row["sha256"]
        ):
            print("Verified existing", target.name)
            continue
        temporary = target.with_suffix(".pt.partial")
        source = (
            url.rstrip("/")
            + "/releases/download/"
            + cfg["release_tag"]
            + "/"
            + row["asset"]
        )
        print("Downloading", row["asset"], flush=True)
        urllib.request.urlretrieve(source, temporary)
        if (
            temporary.stat().st_size != row["bytes"]
            or digest(temporary) != row["sha256"]
        ):
            temporary.unlink()
            raise SystemExit("Checkpoint size/hash mismatch: " + row["asset"])
        temporary.replace(target)
