"""Verify and import checkpoint files downloaded from the shared folder."""

from pathlib import Path
import argparse
import hashlib
import json
import shutil

REPO = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024**2):
            value.update(block)
    return value.hexdigest()


def matches(path, record):
    return (
        path.is_file()
        and path.stat().st_size == record["bytes"]
        and digest(path) == record["sha256"]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--model", default="RIVA-Net")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--fold", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--destination", type=Path, default=REPO / "checkpoints")
    args = parser.parse_args()

    config = json.loads((REPO / "config/release.json").read_text())
    manifest = json.loads((REPO / "config/checkpoint_manifest.json").read_text())
    records = [
        row
        for row in manifest["files"]
        if (args.all or row["model"] == args.model)
        and (args.fold is None or row["fold"] == args.fold)
        and (args.seed is None or row["seed"] == args.seed)
    ]
    if not records:
        raise SystemExit("No checkpoints match the selected model, fold and seed.")

    if args.source_dir is None:
        link = config.get("checkpoint_url")
        if link:
            raise SystemExit(
                f"Download the required files from {link}, then pass --source-dir PATH."
            )
        raise SystemExit(
            "The Google Drive link is not available yet. "
            "If you already have the files, pass --source-dir PATH."
        )

    args.source_dir = args.source_dir.resolve()
    args.destination = args.destination.resolve()
    if not args.source_dir.is_dir():
        raise SystemExit("The source folder does not exist.")
    if (
        args.destination == REPO
        or args.destination.is_relative_to(REPO / "data")
        or args.destination.is_relative_to(REPO / "results")
    ):
        raise SystemExit(
            "Choose a checkpoint folder outside the repository data and results."
        )
    args.destination.mkdir(parents=True, exist_ok=True)

    for record in records:
        name = record["asset"]
        if Path(name).name != name:
            raise SystemExit("Invalid checkpoint filename in the catalog.")
        source = args.source_dir / name
        target = args.destination / name
        if target.exists():
            if not matches(target, record):
                raise SystemExit(
                    "Existing checkpoint does not match the catalog: " + name
                )
            print("Verified", name)
            continue
        if not matches(source, record):
            raise SystemExit("Missing or incorrect source checkpoint: " + name)
        temporary = target.with_suffix(".pt.partial")
        shutil.copyfile(source, temporary)
        if not matches(temporary, record):
            raise SystemExit("Copied checkpoint does not match the catalog: " + name)
        temporary.replace(target)
        print("Imported and verified", name)

    label = "file" if len(records) == 1 else "files"
    print(f"Verified {len(records)} checkpoint {label}. No model was loaded.")
