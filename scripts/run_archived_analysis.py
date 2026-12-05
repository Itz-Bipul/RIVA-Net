"""Explicit opt-in for original frozen-checkpoint inference and XAI, never training."""

from pathlib import Path
import argparse
import os
import ast

REPO = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--with-inference", action="store_true")
    a = p.parse_args()
    if not a.with_inference:
        raise SystemExit(
            "For CPU saved-output reproduction, run reproduce_results.py. Add --with-inference only to intentionally evaluate the archived CUDA checkpoint/XAI functions."
        )
    workspace = a.workspace.resolve()
    if not (workspace / ".riva_reproduction_workspace").exists():
        raise SystemExit("Run prepare_workspace.py first")
    os.environ["RIVA_PROJECT_ROOT"] = str(workspace)
    namespace = {"__name__": "__main__"}
    for name in ["analysis_cells.py", "xai_cells.py", "finish_cells.py"]:
        path = REPO / "archive/analysis" / name
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr
                in ["fit", "fit_transform", "train", "backward", "step"]
            ):
                raise RuntimeError(
                    "Unexpected learning operation in archived analysis: "
                    + node.func.attr
                )
        exec(compile(tree, str(path), "exec"), namespace)
