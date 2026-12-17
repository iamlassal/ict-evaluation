"""Stage 14 synthetic software checks; no researcher annotations or policy."""

import unittest
from unittest.mock import Mock

import torch

from evaluation.models import prepare_smolvlm2, prepare_smolvlm2_text, video_timeline
from evaluation.vqa import QUESTIONS, run_vqa, temporal_input
import test_processors
import test_vqa


class TemporalTests(unittest.TestCase):
    def setUp(self):
        test_vqa.VQATests.setUp(self)
        self.config["input_order"] = "chronological"

    @unittest.skipUnless(test_processors.DEPENDENCIES_PRESENT, "Requires pinned processor dependencies")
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

    def test_matched_controls_share_prompts_and_targets(self):
        all_calls = []
        for order in ("chronological", "shuffled", "reversed", "text-only"):
            config = {**self.config, "input_order": order}
            predict = Mock(return_value={"raw_response": "uncertain"})
            metrics = run_vqa(self.prepared, predict, config, self.root / order)
            self.assertEqual(predict.call_count, len(QUESTIONS))
            all_calls.append(predict.call_args_list)
            self.assertEqual(metrics["per_question"]["human_approach"]["accuracy"], 0)
            self.assertIsNone(metrics["per_question"]["object_presented"]["accuracy"])

        for chronological, shuffled, reversed_, text_only in zip(*all_calls, strict=True):
            for call in (shuffled, reversed_, text_only):
                self.assertEqual(call.args[1], chronological.args[1])
            self.assertEqual(chronological.args[0]["presentation_order"], [0, 1, 2])
            self.assertEqual(sorted(shuffled.args[0]["presentation_order"]), [0, 1, 2])
            self.assertEqual(reversed_.args[0]["presentation_order"], [2, 1, 0])
            self.assertIsNone(text_only.args[0])


if __name__ == "__main__":
    unittest.main()
