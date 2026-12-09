"""Synthetic annotations only; predictor responses are mocked, not real results."""

import contextlib
from copy import deepcopy
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from evaluation.dataset import read_trial
from evaluation.models import video_timeline
from evaluation.vqa import (main, parse_answer, question_cases, read_config, run_vqa,
                            validate_annotation, visual_sample)


class VQATests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.dataset = self.root / "dataset"
        (self.dataset / "splits").mkdir(parents=True)
        for split in ("train", "val", "test"):
            (self.dataset / "splits" / f"{split}.txt").write_text("000001\n000002\n" if split == "val" else "")
        self.annotations = self.root / "annotations"
        self.annotations.mkdir()
        self.prepared = []
        for trial_id, task in (("000001", "robot to human handover"), ("000002", "human to robot handover")):
            trial_path = self.dataset / "trials" / trial_id
            frames = trial_path / "events_visualization"
            frames.mkdir(parents=True)
            (trial_path / "label.json").write_text(json.dumps({"task": task, "outcome": 0}))
            (trial_path / "video_info.txt").write_text("fps_used: 20.0\n")
            for index in range(10):
                Image.new("RGB", (8, 6), (index * 20, 0, 0)).save(frames / f"frame_{index:06d}.jpg")
            annotation = {
                "schema_version": 1, "trial_id": trial_id, "split": "val",
                "source": {"video_info": {"fps_used": "20.0"},
                           "timestamp_basis": "source_frame_index / fps_used"},
                "provenance": {"annotator": "SYNTHETIC TEST ONLY", "annotated_at": "2026-12-08T00:00:00Z",
                               "definitions_version": "synthetic-fixture-v1"},
                "events": {key: {"status": status, "frame": frame,
                                  "timestamp_seconds": frame / 20 if frame is not None else None,
                                  "notes": "SYNTHETIC_EVIDENCE_SENTINEL"}
                           for key, status, frame in (("human_approach", "occurred", None),
                               ("receiver_grasp", "occurred", 2), ("giver_release", "occurred", 6),
                               ("object_drop", "absent", None), ("transfer_completed", "absent", None))},
                "checkpoints": [{"id": "synthetic-checkpoint", "frame": 5, "timestamp_seconds": 0.25,
                                 "phase": "fixture_phase", "human_ready": "yes" if trial_id == "000001"
                                 else "not_applicable"}],
                "failure_cause": "SYNTHETIC_CAUSE_SENTINEL",
            }
            (self.annotations / f"{trial_id}.json").write_text(json.dumps(annotation))
            self.prepared.append((read_trial(self.dataset, trial_id, 3), annotation))
        source = (Path(__file__).resolve().parents[1] / "vqa.toml").read_text()
        for old, new in (( 'definitions_version = ""', 'definitions_version = "synthetic-fixture-v1"'),
                         ('phase_labels = []', 'phase_labels = ["fixture_phase"]'),
                         ('trial_ids = ["000201"]', 'trial_ids = ["000001", "000002"]'),
                         ('frames = 16', 'frames = 3'),
                         ('dataset = "dataset"', f'dataset = "{self.dataset}"'),
                         ('annotations = "annotations/reviewed"', f'annotations = "{self.annotations}"'),
                         ('output = "results/vqa"', f'output = "{self.root / "runs"}"')):
            source = source.replace(old, new)
        self.config_path = self.root / "fixture.toml"
        self.config_path.write_text(source)
        self.config, _ = read_config(self.config_path)

    def test_strict_parsing_and_unknown_temporal_targets(self):
        for raw, expected in ((" YES\n", "yes"), ("uncertain", "uncertain"),
                              ("yes because grasp", "invalid"), ("yes/no", "invalid"),
                              ("", "invalid"), ("yes.", "invalid")):
            self.assertEqual(parse_answer(raw, ("yes", "no", "uncertain")), expected)
        annotation = deepcopy(self.prepared[0][1])
        def order():
            return next(expected for question, _, expected in question_cases(annotation)
                        if question == "grasp_before_release")
        self.assertEqual(order(), "yes")
        annotation["events"]["receiver_grasp"]["frame"] = 8
        self.assertEqual(order(), "no")
        annotation["events"]["receiver_grasp"]["frame"] = 6
        self.assertIsNone(order())
        annotation["events"]["receiver_grasp"]["frame"] = None
        self.assertIsNone(order())
        annotation["events"]["receiver_grasp"]["status"] = "absent"
        self.assertEqual(order(), "not_applicable")
        annotation["events"]["receiver_grasp"]["status"] = "unknown"
        self.assertIsNone(order())

    def test_prefix_uses_original_timing_and_no_future_pixels(self):
        trial = self.prepared[0][0]
        sample = visual_sample(trial, 5, 3)
        self.assertEqual(sample["frame_indices"], [0, 2, 5])
        self.assertEqual(sample["timestamps"], [0, 0.1, 0.25])
        self.assertEqual(video_timeline(sample)["duration"], 0.3)
        self.assertAlmostEqual(sample["frames"][-1].getpixel((0, 0))[0], 100, delta=3)
        self.assertEqual(video_timeline(visual_sample(trial, 5, "all"))["frame_indices"], list(range(6)))
        with self.assertRaisesRegex(ValueError, "Insufficient frames"):
            visual_sample(trial, 1, 3)

    def test_cli_matched_base_adapter_inputs_and_saved_scores(self):
        calls = []
        def predict(sample, prompt):
            self.assertEqual(set(sample), {"trial_id", "task", "frames", "frame_indices", "timestamps",
                                           "fps", "total_frames", "requested_frames"})
            self.assertNotIn("SENTINEL", prompt)
            prefix = "prefix?" in prompt
            self.assertEqual(sample["frame_indices"], [0, 2, 5] if prefix else [0, 4, 9])
            roles = "giver is the robot; the receiver is the human" if sample["trial_id"] == "000001" \
                else "giver is the human; the receiver is the robot"
            self.assertIn(roles, prompt)
            calls.append((sample["trial_id"], prompt, video_timeline(sample)))
            raw = ("uncertain" if "Did the human approach?" in prompt else "yes, I think" if "Was the object dropped?" in prompt
                   else "fixture_phase" if "What phase" in prompt else "Synthetic explanation." if "Why did" in prompt else "yes")
            return {"raw_response": raw, "video": video_timeline(sample), "rendered_prompt": prompt}
        for adapter in ("", "synthetic-adapter"):
            if adapter:
                self.config_path.write_text(self.config_path.read_text().replace('adapter = ""', f'adapter = "{adapter}"'))
            with patch("evaluation.vqa.load_predictor", return_value=(predict, {"model_id": "mock"})) as loader, \
                    patch.dict(sys.modules, {"transformers": SimpleNamespace(set_seed=Mock())}), \
                    contextlib.redirect_stdout(io.StringIO()):
                main([str(self.config_path)])
            self.assertEqual(loader.call_args.kwargs["adapter_path"], adapter or None)
        self.assertEqual(calls[:18], calls[18:])
        outputs = sorted((self.root / "runs").iterdir())
        self.assertEqual(len(outputs), 2)
        output = outputs[0]
        metrics = json.loads((output / "metrics.json").read_text())
        approach = metrics["per_question"]["human_approach"]
        self.assertEqual((approach["scored_count"], approach["accuracy"], approach["uncertain_count"]), (2, 0, 2))
        self.assertEqual(metrics["per_question"]["object_drop"]["invalid_count"], 2)
        self.assertEqual(metrics["per_question"]["human_ready"]["ground_truth_counts"], {"known": 1, "not_applicable": 1})
        self.assertIsNone(metrics["per_question"]["failure_explanation"]["accuracy"])
        rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
        self.assertEqual(len(rows), 18)
        self.assertEqual(rows[6]["checkpoint_id"], "synthetic-checkpoint")
        self.assertEqual(rows[6]["source_total_frames"], 10)
        saved = json.loads((output / "config.json").read_text())
        self.assertEqual(saved["status"], "complete")
        self.assertIn("SYNTHETIC_CAUSE_SENTINEL", json.dumps(saved["annotations_snapshot"]))
        with (output / "manual_scores.csv").open() as stream:
            manual = list(csv.DictReader(stream))
        self.assertEqual(manual[0]["cause_agreement"], "")
        self.assertEqual(manual[0]["raw_response"], "Synthetic explanation.")
        with self.assertRaises(FileExistsError):
            run_vqa(self.prepared, predict, self.config, output)

    def test_missing_targets_and_checkpoints_are_reported_separately(self):
        trial, annotation = deepcopy(self.prepared[0])
        annotation["events"] = {}
        annotation["checkpoints"] = []
        annotation["failure_cause"] = None
        predictor = Mock(return_value={"raw_response": "uncertain"})
        metrics = run_vqa([(trial, annotation)], predictor, self.config, self.root / "missing")
        self.assertEqual(predictor.call_count, 7)
        for question, metric in metrics["per_question"].items():
            self.assertEqual(metric["ground_truth_counts"], {"missing": 1})
            self.assertIsNone(metric["accuracy"])
            self.assertEqual(metric["skipped_count"], int(question in ("phase", "human_ready")))

    def test_unreviewed_mismatched_and_invalid_timing_are_rejected(self):
        trial, original = self.prepared[0]
        validate_annotation(original, trial, self.config)
        for key, value in (("split", "test"), ("trial_id", "000099"), ("provenance", {})):
            annotation = {**original, key: value}
            with self.assertRaises(ValueError):
                validate_annotation(annotation, trial, self.config)
        annotation = deepcopy(original)
        annotation["checkpoints"][0]["timestamp_seconds"] = 0.3
        with self.assertRaisesRegex(ValueError, "source timing"):
            validate_annotation(annotation, trial, self.config)
        with self.assertRaisesRegex(ValueError, "definitions_version"):
            read_config(Path(__file__).resolve().parents[1] / "vqa.toml")
        self.config_path.write_text(self.config_path.read_text().replace('frames = 3', 'frames = 8'))
        with patch("evaluation.vqa.load_predictor") as loader, self.assertRaisesRegex(ValueError, "Insufficient frames"):
            main([str(self.config_path)])
        loader.assert_not_called()

    def test_failure_preserves_completed_rows(self):
        predictor = Mock(side_effect=[{"raw_response": "yes"}, RuntimeError("synthetic failure")])
        output = self.root / "failed"
        with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
            run_vqa(self.prepared, predictor, self.config, output)
        saved = json.loads((output / "config.json").read_text())
        self.assertEqual((saved["status"], saved["completed"]), ("failed", 1))
        self.assertEqual(len((output / "predictions.jsonl").read_text().splitlines()), 1)

    def test_all_frames_toml_semantic_temporal_and_prefix_audits(self):
        source = self.config_path.read_text().replace('frames = 3', 'frames = "all"')
        for order in (None, "chronological", "shuffled", "reversed", "text-only"):
            with self.subTest(order=order):
                self.config_path.write_text(source + (f'\ninput_order = "{order}"\n' if order else ""))
                def predict(sample, prompt):
                    if order == "text-only":
                        self.assertIsNone(sample)
                    else:
                        count = 6 if "prefix?" in prompt else 10
                        self.assertEqual(sample["frame_indices"], list(range(count)))
                        self.assertEqual(len(sample["frames"]), count)
                        self.assertEqual(sample["total_frames"], count)
                        for index, frame in enumerate(sample["frames"]):
                            self.assertAlmostEqual(frame.getpixel((0, 0))[0], index * 20, delta=3)
                    return {"raw_response": "uncertain"}
                with patch("evaluation.vqa.load_predictor", return_value=(predict, {})), \
                        patch.dict(sys.modules, {"transformers": SimpleNamespace(set_seed=Mock())}), \
                        contextlib.redirect_stdout(io.StringIO()):
                    main([str(self.config_path)])
                output = sorted((self.root / "runs").iterdir())[-1]
                saved = json.loads((output / "config.json").read_text())
                self.assertEqual(saved["frames"], "all")
                rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 18)
                for row in rows:
                    audit = row["input"]
                    timing = audit.get("source", audit)
                    count = 0 if order == "text-only" else 6 if row["checkpoint_id"] else 10
                    self.assertEqual(timing["requested_frames"], "all")
                    self.assertEqual(timing["selected_frames"], count)
                    if order not in (None, "text-only"):
                        self.assertEqual(sorted(audit["presented_source_indices"]), list(range(count)))
                        if order == "reversed":
                            self.assertEqual(audit["presented_source_indices"], list(reversed(range(count))))

    def test_all_frames_capacity_failure_reports_counts_without_retry(self):
        for order in (None, "reversed", "text-only"):
            for error in (MemoryError("allocation failed"), RuntimeError("out of memory"),
                          ValueError("context limit exceeded")):
                with self.subTest(order=order, error=error):
                    config = {**self.config, "frames": "all", "questions": ["phase"]}
                    if order:
                        config["input_order"] = order
                    predict = Mock(side_effect=error)
                    output = self.root / f"failed-{order}-{type(error).__name__}"
                    count = 0 if order == "text-only" else 6
                    with self.assertRaisesRegex(RuntimeError, f"frames = 'all'.*{count} selected frames.*No frame-count fallback"):
                        run_vqa(self.prepared, predict, config, output)
                    predict.assert_called_once()
                    saved = json.loads((output / "config.json").read_text())
                    self.assertEqual((saved["status"], saved["completed"]), ("failed", 0))
                    self.assertIn("synthetic-checkpoint", saved["error"])
                    self.assertIn(str(error), saved["error"])


if __name__ == "__main__":
    unittest.main()
