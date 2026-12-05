from pathlib import Path
import sys
import argparse
import json

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Explicit optional RIVA-Net inference; no training"
    )
    p.add_argument("--cell-id", required=True)
    p.add_argument("--images-root", required=True, type=Path)
    p.add_argument("--assets-dir", required=True, type=Path)
    p.add_argument("--mode", choices=["full", "plain", "plain-seed"], default="full")
    p.add_argument("--seed", type=int, choices=[42, 123, 2026], default=42)
    p.add_argument("--temperature", action="store_true")
    p.add_argument("--device")
    a = p.parse_args()
    from rivanet_repro.inference import predict_cell

    print(
        json.dumps(
            predict_cell(
                REPO,
                a.cell_id,
                a.images_root,
                a.assets_dir,
                a.mode,
                a.seed,
                a.temperature,
                a.device,
            ),
            indent=2,
        )
    )
