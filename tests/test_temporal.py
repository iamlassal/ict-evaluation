"""Stage 14 synthetic software checks; no researcher annotations or policy."""

from copy import deepcopy
import contextlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from evaluation.models import prepare_smolvlm2, prepare_smolvlm2_text, video_timeline
from evaluation.vqa import main, read_config, run_vqa, temporal_input, validate_annotation
import test_processors
import test_vqa


class TemporalTests(unittest.TestCase):
    def setUp(self):
        test_vqa.VQATests.setUp(self)
        self.config.update(input_order="chronological", questions=["grasp_before_release", "phase", "next_action"],
                           action_labels=["fixture_wait", "fixture_release"], release_label="fixture_release",
                           action_policy_version="SYNTHETIC-POLICY-NOT-FOR-ROBOTS")
        for index, (trial, annotation) in enumerate(self.prepared):
            annotation["provenance"]["action_policy_version"] = self.config["action_policy_version"]
            annotation["checkpoints"][0].update(acceptable_actions=["fixture_wait", "uncertain"],
                                                 release_safe=False if index == 0 else None)
            (self.annotations / f"{trial['trial_id']}.json").write_text(json.dumps(annotation))

    def test_pixels_permutation_source_provenance_and_text_only_processor(self):
        processor = test_processors.ProcessorTests().make_processor("smolvlm2")
        trial = self.prepared[0][0]
        base, _ = temporal_input(trial, 5, self.config)
        original, _, _ = prepare_smolvlm2(processor, base, "question")
        for order in ("chronological", "shuffled", "reversed"):
            config = {**self.config, "input_order": order}
            sample, audit = temporal_input(trial, 5, config)
            self.assertEqual(audit, temporal_input(trial, 5, config)[1])
            self.assertEqual(sorted(audit["presented_source_indices"]), [0, 2, 5])
            self.assertEqual(audit["presentation_timestamps"], [0, .1, .25])
            inputs, _, timing = prepare_smolvlm2(processor, sample, "question")
            torch.testing.assert_close(inputs["pixel_values"], original["pixel_values"][:, audit["presentation_order"]])
            self.assertEqual(timing["presented_source_indices"], audit["presented_source_indices"])
            self.assertEqual(timing["source"], video_timeline(sample))
            self.assertEqual(sample["frame_indices"], [0, 2, 5])
            if order == "reversed":
                self.assertEqual(timing["presented_source_indices"], [5, 2, 0])
        bad = {**base, "frame_indices": [5, 2, 0]}
        with self.assertRaisesRegex(ValueError, "chronological"):
            prepare_smolvlm2(processor, bad, "question")
        # Local tokenizers have no checkpoint chat template. Real inference loads
        # the cached checkpoint's template (also exercised by smoke_temporal.py).
        processor.chat_template = ("{% for message in messages %}{% for item in message['content'] %}"
                                   "{{ item['text'] }}{% endfor %}{% endfor %}")
        inputs, rendered, timing = prepare_smolvlm2_text(processor, "question")
        self.assertNotIn("pixel_values", inputs)
        self.assertNotIn(processor.image_token_id, inputs["input_ids"][0].tolist())
        self.assertNotIn(processor.video_token, rendered)
        self.assertEqual(timing["processed_frames"], 0)

    def test_matched_cli_controls_prefixes_targets_and_action_scores(self):
        all_rows = []
        for order in ("chronological", "shuffled", "reversed", "text-only"):
            # Existing Stage 13 TOML plus only the new options.
            source = self.config_path.read_text()
            for key in ("questions", "action_labels", "action_policy_version", "release_label"):
                source += f"\n{key} = {json.dumps(self.config[key])}"
            path = self.root / f"{order}.toml"
            path.write_text(source + f'\ninput_order = "{order}"\n')
            def predict(sample, prompt):
                self.assertNotIn("SENTINEL", prompt)
                self.assertNotIn("SYNTHETIC-POLICY", prompt)
                if order == "text-only":
                    self.assertIsNone(sample)
                    self.assertNotIn("chronological", prompt)
                else:
                    prefix = "prefix?" in prompt
                    self.assertEqual(sample["total_frames"], 6 if prefix else 10)
                    self.assertEqual(sample["frame_indices"], [0, 2, 5] if prefix else [0, 4, 9])
                    self.assertNotIn("outcome", sample)
                    self.assertNotIn("phase", sample)
                return {"raw_response": "fixture_release" if "robot do next" in prompt else
                        "fixture_phase" if "What phase" in prompt else "yes"}
            with patch("evaluation.vqa.load_predictor", return_value=(predict, {"model_id": "mock"})), \
                    patch.dict(sys.modules, {"transformers": SimpleNamespace(set_seed=Mock())}), \
                    contextlib.redirect_stdout(io.StringIO()):
                main([str(path)])
            output = sorted((self.root / "runs").iterdir())[-1]
            rows = [json.loads(line) for line in (output / "predictions.jsonl").read_text().splitlines()]
            metrics = json.loads((output / "metrics.json").read_text())
            self.assertEqual(len(rows), 6)
            self.assertEqual(metrics["release_safety"]["unsafe_release_count"], 1)
            self.assertEqual(metrics["release_safety"]["release_with_unknown_safety_count"], 1)
            self.assertEqual(metrics["per_question"]["next_action"]["accuracy"], 0)
            all_rows.append(rows)
        for rows in all_rows[1:]:
            self.assertEqual([r["expected"] for r in rows], [r["expected"] for r in all_rows[0]])
        for rows in all_rows[1:3]:
            self.assertEqual([r["prompt"] for r in rows], [r["prompt"] for r in all_rows[0]])
        predictor = Mock(return_value={"raw_response": "uncertain"})
        metrics = run_vqa(self.prepared, predictor, self.config, self.root / "multiple")
        self.assertEqual(metrics["per_question"]["next_action"]["accuracy"], 1)
        self.assertEqual(metrics["per_question"]["phase"]["accuracy"], 0)

    def test_missing_policy_targets_and_prefix_boundaries(self):
        prepared = deepcopy(self.prepared)
        for _, annotation in prepared:
            annotation["checkpoints"][0].update(acceptable_actions=None, release_safe=None)
        config = {**self.config, "questions": ["next_action"], "action_labels": [], "action_policy_version": ""}
        predict = Mock()
        metrics = run_vqa(prepared, predict, config, self.root / "missing")
        predict.assert_not_called()
        self.assertEqual(metrics["per_question"]["next_action"]["ground_truth_counts"], {"missing": 2})
        validate_annotation(prepared[0][1], prepared[0][0], config)
        with self.assertRaisesRegex(ValueError, "action_policy_version"):
            validate_annotation(self.prepared[0][1], self.prepared[0][0],
                                {**self.config, "action_policy_version": "different"})
        with self.assertRaisesRegex(ValueError, "Insufficient frames"):
            temporal_input(self.prepared[0][0], 1, self.config)
        # Unobserved suffix length/pixels cannot influence prefix sampling or permutation.
        trial = self.prepared[0][0]
        for order in ("chronological", "shuffled", "reversed", "text-only"):
            config = {**self.config, "input_order": order}
            sample, audit = temporal_input(trial, 5, config)
            shorter, short_audit = temporal_input({**trial, "frame_paths": trial["frame_paths"][:6]}, 5, config)
            self.assertEqual(audit, short_audit)
            if sample is not None:
                self.assertEqual([f.tobytes() for f in sample["frames"]], [f.tobytes() for f in shorter["frames"]])
        with self.assertRaisesRegex(ValueError, "definitions_version"):
            read_config(Path(__file__).resolve().parents[1] / "temporal.toml")


if __name__ == "__main__":
    unittest.main()
