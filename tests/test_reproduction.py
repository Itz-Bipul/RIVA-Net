from pathlib import Path
import unittest
import sys
import ast
import hashlib
import json
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from rivanet_repro.metrics import metrics, calibration, holm, softmax, f1_from_confusion
from rivanet_repro.inference import crop
from PIL import Image


class ReproductionTests(unittest.TestCase):
    def test_perfect_eight_class_predictions(self):
        y = np.arange(8)
        p = np.eye(8)
        r = metrics(y, p)
        self.assertEqual(r["macro_f1"], 1)
        self.assertEqual(r["accuracy"], 1)
        self.assertEqual(r["nll"], 0)
        self.assertEqual(r["ece"], 0)
        self.assertEqual(r["brier"], 0)

    def test_fixed_ontology_not_observed_only(self):
        self.assertEqual(f1_from_confusion(np.diag([1, 0, 0, 0, 0, 0, 0, 0])), 1 / 8)

    def test_holm_adjustment(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_adjust_within_seed_before_mean(self):
        p = np.array([[0.9, 0.1], [0.3, 0.7]])
        prior = np.array([0.8, 0.2])
        tau = np.array([0.2, 0.9])
        correct = np.mean(
            [softmax(np.log(x) - t * np.log(prior)) for x, t in zip(p, tau)], axis=0
        )
        incorrect = softmax(np.log(p.mean(0)) - tau.mean() * np.log(prior))
        self.assertGreater(float(np.max(abs(correct - incorrect))), 1e-3)

    def test_cropping_padding(self):
        im = Image.new("RGB", (10, 10), "white")
        out = crop(im, 1, 1, 8)
        self.assertEqual(out.size, (8, 8))
        self.assertEqual(out.getpixel((0, 0)), (0, 0, 0))
        self.assertEqual(out.getpixel((4, 4)), (255, 255, 255))

    def test_exact_fitted_class_ast_and_globals(self):
        tree = ast.parse((REPO / "src/rivanet_repro/model.py").read_text())
        model = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RIVANet"
        )
        expected = json.loads(
            (REPO / "provenance/recorded_analysis_environment.json").read_text()
        )["class_source_sha256"]
        self.assertEqual(
            hashlib.sha256(ast.unparse(model).encode()).hexdigest(), expected
        )
        constants = {
            n.targets[0].id: ast.literal_eval(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        }
        self.assertEqual(constants["K"], 8)
        self.assertEqual(constants["DROP_PATH"], 0.1)

    def test_portable_analysis_has_no_learning_or_network_calls(self):
        for name in ["metrics.py", "analysis.py", "plots.py", "reference.py"]:
            tree = ast.parse((REPO / "src/rivanet_repro" / name).read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(
                        node.func.attr,
                        {
                            "fit",
                            "fit_transform",
                            "train",
                            "backward",
                            "step",
                            "urlretrieve",
                            "urlopen",
                        },
                        name,
                    )


if __name__ == "__main__":
    unittest.main()
