"""Set the actual public repository URL after creation, then refresh integrity hashes."""

from pathlib import Path
import argparse
import json
import re
import hashlib

REPO = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--archive-doi")
    a = p.parse_args()
    if not re.fullmatch(
        r"https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/?", a.url
    ):
        raise SystemExit("Expected https://github.com/OWNER/REPOSITORY")
    url = a.url.rstrip("/")
    for name in ["release.json", "checkpoint_manifest.json"]:
        path = REPO / "config" / name
        obj = json.loads(path.read_text())
        obj["repository_url"] = url
        if a.archive_doi:
            obj["archive_doi"] = a.archive_doi
        path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    path = REPO / "CITATION.cff"
    obj = json.loads(path.read_text())
    obj["repository-code"] = url
    if a.archive_doi:
        obj["doi"] = a.archive_doi.removeprefix("https://doi.org/")
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    availability = REPO / "docs/DATA_AND_CODE_AVAILABILITY.txt"
    availability.write_text(
        availability.read_text(encoding="utf-8").replace("[need to complete]", url, 1),
        encoding="utf-8",
    )
    manifest = REPO / "provenance/package_manifest.json"
    if manifest.exists():
        obj = json.loads(manifest.read_text())
        for row in obj["files"]:
            f = REPO / row["path"]
            row.update(
                bytes=f.stat().st_size,
                sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            )
        manifest.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    print(
        "Repository URL configured. Fill author names in CITATION.cff, then run verify_package.py."
    )
