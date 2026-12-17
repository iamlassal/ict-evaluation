"""Lightweight annotation integration checks with a mocked model."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from evaluation.vqa import ANSWERS, QUESTIONS, load_annotations, main, parse_answer, question_cases, read_config, run_vqa


class VQATests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "splits").mkdir(parents=True)
        for split, ids in (("train", ""), ("val", "000001\n"), ("test", "000002\n")):
            (self.dataset / "splits" / f"{split}.txt").write_text(ids)

        trial = self.dataset / "trials" / "000001"
        frames = trial / "events_visualization"
        frames.mkdir(parents=True)
        (trial / "label.json").write_text(json.dumps({"task": "robot to human handover", "outcome": 0}))
        (trial / "video_info.txt").write_text("fps_used: 20.0\n")
        for index in range(10):
            Image.new("RGB", (8, 6), (index * 20, 0, 0)).save(frames / f"frame_{index:06d}.jpg")

        self.annotations = self.dataset / "annotations"
        self.annotations.mkdir()
        self.annotation_path = self.annotations / "000001.json"
        self.annotation = {
            "schema_version": 1, "trial_id": "000001", "state": "complete", "notes": "FIXTURE_SENTINEL",
            "events": {key: {"status": status, "frame": frame} for key, status, frame in (
                ("human_approach", "occurred", 1), ("object_presented", "uncertain", None),
                ("receiver_grasp", "occurred", 2), ("giver_release", "occurred", 6),
                ("object_drop", "not_occurred", None), ("transfer_completed", "not_applicable", None),
            )},
        }
        self.annotation_path.write_text(json.dumps(self.annotation))
        source = (Path(__file__).resolve().parents[1] / "vqa.toml").read_text()
        source = source.replace('annotations = "dataset/annotations"\n', "")
        source = source.replace('dataset = "dataset"', f'dataset = "{self.dataset}"')
        source = source.replace('output = "results/vqa"', f'output = "{self.root / "runs"}"')
        self.config_path = self.root / "fixture.toml"
        self.config_path.write_text(source.replace("frames = 16", "frames = 3") + '\ntrial_ids = ["000001"]\n')
        self.config, _ = read_config(self.config_path)
        self.prepared = load_annotations(self.config, ["000001"])

    def test_sidecar_loading_and_order_targets(self):
        _, annotation = self.prepared[0]
        self.assertEqual(dict(question_cases(annotation)), dict(zip(
            QUESTIONS, ("yes", None, "yes", "yes", "no", "not_applicable", "yes"), strict=True,
        )))
        self.assertEqual(annotation["events"]["receiver_grasp"]["timestamp_seconds"], .1)
        self.assertEqual(json.loads(self.annotation_path.read_text()), self.annotation)
        annotation = deepcopy(annotation)
        grasp = annotation["events"]["receiver_grasp"]
        for frame, expected in ((8, "no"), (6, None), (None, None)):
            grasp["frame"] = frame
            self.assertEqual(dict(question_cases(annotation))["grasp_before_release"], expected)
        grasp["status"] = "absent"
        self.assertEqual(dict(question_cases(annotation))["grasp_before_release"], "not_applicable")

    def test_incomplete_sidecars_and_invalid_fields(self):
        for updates, error in (
            ({"state": "in_progress"}, "No completed annotations"),
            ({"trial_id": "000002"}, "schema or trial ID mismatch"),
            ({"events": {"object_drop": {"status": "typo"}}}, "invalid status"),
            ({"events": {"receiver_grasp": {"status": "occurred", "frame": 10}}}, "invalid event frame"),
        ):
            with self.subTest(updates=updates), self.assertRaisesRegex(ValueError, error):
                self.annotation_path.write_text(json.dumps({**self.annotation, **updates}))
                load_annotations(self.config, ["000001"])

    def test_cli_saves_uncertainty_and_scoring_for_all_seven_questions(self):
        def predict(sample, prompt):
            self.assertEqual(sample["frame_indices"], [0, 4, 9])
            self.assertNotIn("outcome", sample)
            self.assertNotIn("FIXTURE_SENTINEL", prompt)
            return {"raw_response": "no, I think" if QUESTIONS["object_drop"] in prompt else " Uncertain.\n"}

        with patch("evaluation.vqa.load_predictor", return_value=(predict, {})), \
                patch.dict(sys.modules, {"transformers": SimpleNamespace(set_seed=Mock())}):
            main([str(self.config_path)])

        output, = (self.root / "runs").iterdir()
        saved = json.loads((output / "config.json").read_text())
        self.assertEqual((saved["status"], saved["completed"]), ("complete", 7))
        self.assertEqual(set(saved["annotations_snapshot"]), {"000001"})
        rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
        self.assertEqual([row["question_id"] for row in rows], list(QUESTIONS))
        metric = json.loads((output / "metrics.json").read_text())["per_question"]
        approach = metric["human_approach"]
        self.assertEqual((approach["scored_count"], approach["accuracy"], approach["uncertain_count"]), (1, 0, 1))
        self.assertEqual(metric["object_drop"]["invalid_count"], 1)
        for question, status in (("object_presented", "missing"), ("transfer_completed", "not_applicable")):
            self.assertEqual(metric[question]["ground_truth_counts"], {status: 1})
            self.assertEqual(metric[question]["scored_count"], 0)
            self.assertIsNone(metric[question]["accuracy"])

        for raw, expected in ((" YES.\n", "yes"), ("No.", "no"), ("not_applicable", "not_applicable"),
                              ("yes/no", "invalid"), ("yes..", "invalid"), ("yes. I saw it.", "invalid")):
            self.assertEqual(parse_answer(raw, ANSWERS), expected)

    def test_foreign_trial_fails_before_model_load(self):
        self.config_path.write_text(self.config_path.read_text().replace('["000001"]', '["000002"]'))
        with patch("evaluation.vqa.load_predictor") as loader, self.assertRaisesRegex(ValueError, "not in val"):
            main([str(self.config_path)])
        loader.assert_not_called()

    def test_failure_keeps_existing_prediction_and_metrics(self):
        predict = Mock(side_effect=[{"raw_response": "yes"}, RuntimeError("synthetic failure")])
        output = self.root / "failed"
        with self.assertRaisesRegex(RuntimeError, "000001 question object_presented.*3 selected frames.*synthetic failure"):
            run_vqa(self.prepared, predict, self.config, output)
        saved = json.loads((output / "config.json").read_text())
        self.assertEqual((saved["status"], saved["completed"]), ("failed", 1))
        metric = json.loads((output / "metrics.json").read_text())["per_question"]
        self.assertEqual(metric["human_approach"]["accuracy"], 1)
        with self.assertRaises(FileExistsError):
            run_vqa(self.prepared, predict, self.config, output)


if __name__ == "__main__":
    unittest.main()
