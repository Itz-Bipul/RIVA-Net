from pathlib import Path
import argparse
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=REPO / "outputs/figures")
    p.add_argument("--analysis-dir", type=Path)
    a = p.parse_args()
    from rivanet_repro.plots import render_all

    render_all(REPO, a.output, a.analysis_dir)
