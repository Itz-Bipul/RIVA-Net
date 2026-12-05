from pathlib import Path
import sys
import argparse
import json

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from rivanet_repro.analysis import reproduce_all

if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Reproduce fixed-prediction analyses without training or model inference"
    )
    p.add_argument("--output", type=Path, default=REPO / "outputs/reproduced")
    p.add_argument("--draws", type=int, default=10000)
    a = p.parse_args()
    r = reproduce_all(REPO, a.output, a.draws)
    print(
        json.dumps(
            {
                "passed": r["passed"],
                "checks": len(r["checks"]),
                "output": str(a.output),
            },
            indent=2,
        )
    )
