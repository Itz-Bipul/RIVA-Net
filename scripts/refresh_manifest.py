"""Update the file manifest after editing the repository."""

from pathlib import Path
import json
import hashlib

REPO = Path(__file__).resolve().parents[1]


def included(f):
    rel = f.relative_to(REPO)
    ignored = {
        ".git",
        ".venv",
        "venv",
        "outputs",
        "checkpoints",
        "__pycache__",
        ".ipynb_checkpoints",
        ".pytest_cache",
        "build",
        "dist",
        "release_assets",
    }
    return (
        f.is_file()
        and not any(p in ignored or p.endswith(".egg-info") for p in rel.parts)
        and not rel.as_posix().startswith("data/raw/")
        and rel.as_posix() != "provenance/package_manifest.json"
        and f.suffix not in {".pyc", ".pyo", ".pt", ".pth", ".safetensors", ".partial"}
        and not f.name.startswith(".env")
    )


if __name__ == "__main__":
    files = []
    for f in sorted(REPO.rglob("*")):
        if included(f):
            files.append(
                dict(
                    path=f.relative_to(REPO).as_posix(),
                    bytes=f.stat().st_size,
                    sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                )
            )
    (REPO / "provenance/package_manifest.json").write_text(
        json.dumps(
            dict(
                schema_version=1,
                excludes="Generated outputs, raw downloads, checkpoints, caches, Git internals and this manifest itself.",
                files=files,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print("Manifest refreshed:", len(files), "files")
