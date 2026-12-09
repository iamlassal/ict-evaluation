import csv
import contextlib
import io
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evaluation.evaluate import run_evaluation
from evaluation.labels import LABELS
from evaluation.prompts import classification_prompt, normalize_response
from evaluation.models import video_timeline
from evaluation.reasoning import main, parse_outcome, read_config, reasoning_prompt


class ReasoningTests(unittest.TestCase):
    def test_final_outcome_and_direction(self):
        for task, labels in LABELS.items():
            for label in labels:
                self.assertEqual(parse_outcome(f"The grasp is uncertain.\nOUTCOME: {label}\n", task), label)
        self.assertEqual(parse_outcome("OUTCOME: no_release", "robot to human handover"), "invalid")
        self.assertEqual(parse_outcome("OUTCOME: no_grasp", "human to robot handover"), "invalid")

    def test_missing_conflicting_invalid_or_nonfinal_outcomes(self):
        for response in ("", "success", "The outcome was success.", "OUTCOME: uncertain",
                         "OUTCOME: success or drop", "OUTCOME: success\nMore text.",
                         "OUTCOME: drop\nOUTCOME: success", "OUTCOME: success\nOUTCOME: success",
                         "OUTCOME: bogus\nOUTCOME: success", "**OUTCOME: drop**\nOUTCOME: success",
                         "I think OUTCOME: success", "OUTCOME: success."):
            with self.subTest(response=response):
                self.assertEqual(parse_outcome(response, "robot to human handover"), "invalid")

    def test_prompts_and_legacy_normalization(self):
        for task, labels in LABELS.items():
            prompt = reasoning_prompt(task)
            self.assertIn(f"Valid labels: {', '.join(labels)}.", prompt)
            self.assertIn("chronological order", prompt)
            self.assertIn("uncertain", prompt)
            for strategy in ("minimal", "observation-guided"):
                self.assertEqual(reasoning_prompt(task, strategy), classification_prompt(task, strategy))
            self.assertEqual(normalize_response("A transfer.\nOUTCOME: success", task), "invalid")

    def test_scoring_raw_text_and_no_target_leakage(self):
        samples = [{"trial_id": "a", "task": "robot to human handover", "outcome": 0},
                   {"trial_id": "b", "task": "human to robot handover", "outcome": 2}]
        raw = "The object moves toward the receiver. Grasp is uncertain.\nOUTCOME: success"
        def predict(sample, prompt):
            self.assertNotIn("outcome", sample)
            self.assertEqual(prompt, reasoning_prompt(sample["task"]))
            return {"raw_response": raw if sample["trial_id"] == "a" else "OUTCOME: no_grasp",
                    "video": {"frame_indices": [0, 9], "timestamps": [0, 0.45]}}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "run"
            metrics = run_evaluation(samples, predict, {"model": "smolvlm2", "prompt": "reasoning"},
                                     output, prompt_builder=reasoning_prompt, response_parser=parse_outcome)
            self.assertEqual(metrics["overall"]["count"], 2)
            self.assertEqual(metrics["overall"]["accuracy"], 0.5)
            self.assertEqual(metrics["overall"]["invalid_count"], 1)
            with (output / "predictions.csv").open(newline="") as stream:
                self.assertEqual(next(csv.DictReader(stream))["raw_response"], raw)
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(config["recordings"]["a"]["video"]["frame_indices"], [0, 9])

    def test_example_configuration(self):
        config, source = read_config(Path(__file__).resolve().parents[1] / "reasoning.toml")
        self.assertEqual(config["prompt"], "reasoning")
        self.assertEqual(config["max_new_tokens"], 192)
        self.assertIn("#", source)

    def test_all_frames_toml_reuses_classification_runner_and_saves_counts(self):
        source = (Path(__file__).resolve().parents[1] / "reasoning.toml").read_text()
        samples = [{"trial_id": str(count), "task": "robot to human handover", "outcome": 0,
                    "frames": [object()] * count, "frame_indices": list(range(count)),
                    "fps": 20., "total_frames": count, "requested_frames": "all"} for count in (3, 5)]
        dataset = Mock(trials=samples, validation={"participant_check": {}, "splits": {}})
        dataset.__len__ = Mock(return_value=2)
        dataset.__getitem__ = Mock(side_effect=samples.__getitem__)
        def predict(sample, prompt):
            self.assertNotIn("outcome", sample)
            return {"raw_response": "OUTCOME: success", "video": video_timeline(sample)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reasoning.toml"
            output = Path(directory) / "runs"
            path.write_text(source.replace('frames = 16', 'frames = "all"').replace('limit = 1', 'limit = 0')
                            .replace('output = "results/reasoning"', f'output = "{output}"'))
            loader = Mock(return_value=dataset)
            with patch("evaluation.reasoning.load_predictor", return_value=(predict, {"generation": {}})), \
                    patch.dict(sys.modules, {"evaluation.dataset": SimpleNamespace(HandoverDataset=loader),
                                             "transformers": SimpleNamespace(set_seed=Mock())}), \
                    contextlib.redirect_stdout(io.StringIO()):
                main([str(path)])
            self.assertEqual(loader.call_args.args[2], "all")
            saved = json.loads(next(output.glob("*/config.json")).read_text())
            self.assertEqual(saved["frames"], "all")
            for count in (3, 5):
                timing = saved["recordings"][str(count)]["video"]
                self.assertEqual(timing["requested_frames"], "all")
                self.assertEqual(timing["selected_frames"], count)
                self.assertEqual(timing["frame_indices"], list(range(count)))
