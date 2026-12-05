"""Download and verify the original RIVA dataset."""

from pathlib import Path, PurePosixPath
import argparse
import json
import urllib.request
import hashlib
import zipfile
import shutil

REPO = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--destination", type=Path, default=REPO / "data/raw")
    p.add_argument("--archive", type=Path)
    p.add_argument("--extract", action="store_true")
    a = p.parse_args()
    spec = json.loads((REPO / "config/study.json").read_text())["raw_dataset"]
    a.destination.mkdir(parents=True, exist_ok=True)
    archive = a.archive or a.destination / spec["filename"]
    if not archive.exists():
        temporary = archive.with_suffix(".zip.partial")
        print("Downloading original data:", spec["doi"], flush=True)
        urllib.request.urlretrieve(spec["url"], temporary)
        temporary.replace(archive)
    h = hashlib.md5()
    with archive.open("rb") as f:
        while block := f.read(8 * 1024**2):
            h.update(block)
    if h.hexdigest() != spec["md5"]:
        raise SystemExit(
            "Source archive MD5 differs from the pinned Zenodo record. Keep the file and inspect the source version before using it."
        )
    print("Verified original archive", h.hexdigest())
    if a.extract:
        root = a.destination.resolve()
        with zipfile.ZipFile(archive) as z:
            for item in z.infolist():
                relative = PurePosixPath(item.filename.replace("\\", "/"))
                if (
                    relative.is_absolute()
                    or ".." in relative.parts
                    or ":" in relative.parts[0]
                    or ((item.external_attr >> 16) & 0o170000) == 0o120000
                ):
                    raise ValueError("Unsafe source archive member")
                target = (root / Path(*relative.parts)).resolve()
                if not target.is_relative_to(root):
                    raise ValueError("Archive path outside destination")
                if item.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with z.open(item) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
        print("Extracted source data to", root)
