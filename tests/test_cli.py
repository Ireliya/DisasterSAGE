import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pyscripts.evaluate import main as evaluate
from pyscripts.run_inference import existing_predictions, main as infer


class CLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "rgb.png").touch()
        self.data = self.root / "data.json"
        self.data.write_text(json.dumps({"x": {"question": "q", "image": "rgb.png", "answer_type": "mcq", "answer": "A", "level": "L1", "disaster": "fire"}}))

    def test_help_does_not_require_torch(self):
        for module in ("pyscripts.run_inference", "pyscripts.evaluate", "pyscripts.verify_checkpoint"):
            result = subprocess.run([sys.executable, "-m", module, "--help"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_dry_run_does_not_import_torch_or_write_outputs(self):
        output = self.root / "output"
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            infer(["--data", str(self.data), "--dataset-root", str(self.root), "--dry-run", "--output-dir", str(output)])
        self.assertEqual(json.loads(stdout.getvalue())["selected_samples"], 1)
        self.assertFalse(output.exists())
        self.assertNotIn("torch", sys.modules)

    def test_partial_and_duplicate_predictions_rejected(self):
        pred = self.root / "predictions.jsonl"
        pred.write_text("")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            evaluate(["--data", str(self.data), "--predictions", str(pred), "--output", str(self.root / "metrics.json")])
        row = {"id": "x", "prediction": "<answer>A</answer>"}
        pred.write_text((json.dumps(row) + "\n") * 2)
        with self.assertRaises(ValueError):
            existing_predictions(pred, {"x"})
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            evaluate(["--data", str(self.data), "--predictions", str(pred), "--output", str(self.root / "metrics.json")])

    def test_evaluation_uses_reference_not_prediction_gold(self):
        pred = self.root / "predictions.jsonl"
        pred.write_text(json.dumps({"id": "x", "prediction": "<answer>A</answer>", "gold": "B"}) + "\n")
        output = self.root / "metrics.json"
        with contextlib.redirect_stdout(io.StringIO()):
            evaluate(["--data", str(self.data), "--predictions", str(pred), "--output", str(output)])
        self.assertEqual(json.loads(output.read_text())["micro_avg"], 100)

    def test_resume_checks_unknown_ids_and_incomplete_last_line(self):
        pred = self.root / "predictions.jsonl"
        pred.write_text(json.dumps({"id": "unknown", "prediction": "x"}) + "\n")
        with self.assertRaises(ValueError):
            existing_predictions(pred, {"x"})
        pred.write_text(json.dumps({"id": "x", "prediction": "x"}))
        with self.assertRaises(ValueError):
            existing_predictions(pred, {"x"})

    def test_inference_writes_raw_output_and_resume_skips_model(self):
        output = self.root / "run"
        command = ["--data", str(self.data), "--dataset-root", str(self.root), "--output-dir", str(output)]
        runner = Mock(revision="test-revision")
        runner.generate.return_value = {"prediction": "unrepaired response", "input_tokens": 5, "generated_tokens": 2, "reached_token_limit": False, "seconds": 0.01}
        with patch("disastersage.model.DisasterSAGE", return_value=runner), contextlib.redirect_stderr(io.StringIO()):
            infer(command)
        row = json.loads((output / "predictions.jsonl").read_text())
        self.assertEqual(row["prediction"], "unrepaired response")
        self.assertFalse(row["answer_block_present"])
        self.assertEqual(row["gold"], "A")
        with patch("disastersage.model.DisasterSAGE") as model, contextlib.redirect_stderr(io.StringIO()):
            infer(command + ["--resume"])
            model.assert_not_called()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            infer(command + ["--resume", "--max-new-tokens", "17"])
