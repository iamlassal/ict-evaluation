"""Real CPU processor tests with local tokenizers; no checkpoint/network access."""

import importlib.util
import unittest
from unittest.mock import patch

from evaluation.models import (prepare_qwen3vl, prepare_smolvlm2,
                               prepare_qwen3vl_few_shot, prepare_smolvlm2_few_shot)
from evaluation.labels import LABELS
from evaluation.prompts import PROMPT_STRATEGIES, classification_prompt

DEPENDENCIES_PRESENT = all(importlib.util.find_spec(name) is not None for name in
                           ("torch", "torchvision", "transformers", "numpy", "PIL", "num2words", "tokenizers"))


@unittest.skipUnless(DEPENDENCIES_PRESENT, "Install project dependencies to run real CPU processor tests")
class ProcessorTests(unittest.TestCase):
    def setUp(self):
        import transformers
        self.assertEqual(transformers.__version__, "4.57.1")

    def make_processor(self, name):
        from tokenizers import Tokenizer, models, pre_tokenizers
        from transformers import (PreTrainedTokenizerFast, Qwen2TokenizerFast, Qwen2VLImageProcessor,
                                  Qwen3VLProcessor, SmolVLMProcessor, SmolVLMImageProcessor)
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
        from transformers.models.smolvlm.video_processing_smolvlm import SmolVLMVideoProcessor

        tokens = ["[UNK]", "[PAD]", "<|image_pad|>", "<|video_pad|>", "<|vision_start|>",
                  "<|vision_end|>", "<image>", "<fake_token_around_image>", "<global-img>",
                  "<end_of_utterance>", "<|im_start|>", "<|im_end|>"]
        backend = Tokenizer(models.WordLevel({token: i for i, token in enumerate(tokens)}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tokenizer_class = Qwen2TokenizerFast if name == "qwen3vl" else PreTrainedTokenizerFast
        tokenizer = tokenizer_class(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
                                    additional_special_tokens=tokens[2:])
        tokenizer.model_input_names = ["input_ids", "attention_mask"]
        if name == "qwen3vl":
            # A local template replaces the checkpoint template in this offline
            # processor test. The CLI always loads the actual checkpoint template.
            template = (
                "{% for message in messages %}{% for item in message['content'] %}"
                "{% if item['type'] == 'video' %}<|vision_start|><|video_pad|><|vision_end|>"
                "{% else %}{{ item['text'] }}{% endif %}{% endfor %}{% endfor %}"
            )
            return Qwen3VLProcessor(
                image_processor=Qwen2VLImageProcessor(), tokenizer=tokenizer,
                video_processor=Qwen3VLVideoProcessor(size={"shortest_edge": 2048, "longest_edge": 8192}),
                chat_template=template,
            )
        return SmolVLMProcessor(
            image_processor=SmolVLMImageProcessor(), tokenizer=tokenizer,
            video_processor=SmolVLMVideoProcessor(size={"longest_edge": 32}, max_image_size={"longest_edge": 32}),
            image_seq_len=4,
        )

    def check_processor(self, name, count, prompt="Classify this handover.", all_frames=False):
        import numpy as np
        import torch
        from PIL import Image

        processor = self.make_processor(name)
        indices = [0, 19, 41, 63][:count]
        values = [10, 60, 110, 160][:count]
        if all_frames or count > 4:
            indices = list(range(count)) if all_frames else np.linspace(0, count*3-1, count, dtype=np.int64).tolist()
            values = [i % 256 for i in range(count)]
        # These sampling limits must have no effect on already selected frames.
        processor.video_processor.num_frames = 2
        if name == "qwen3vl":
            processor.video_processor.max_frames = 4
        sample = {"frames": [Image.new("RGB", (32, 32), (value,)*3) for value in values],
                  "frame_indices": indices, "fps": 20.0, "total_frames": count if all_frames else max(64, count*3),
                  "requested_frames": "all" if all_frames else count,
                  "timestamps": [i / 20 for i in indices]}
        prepare = prepare_qwen3vl if name == "qwen3vl" else prepare_smolvlm2
        with patch.object(processor.video_processor, "sample_frames", side_effect=AssertionError("resampling forbidden")), \
             patch.object(processor.video_processor, "_preprocess", wraps=processor.video_processor._preprocess) as preprocess, \
             patch.object(processor.tokenizer, "_call_one", wraps=processor.tokenizer._call_one) as tokenize:
            inputs, _, audit = prepare(processor, sample, prompt)
        # Check actual frames arriving at the real video processor before resizing.
        observed = preprocess.call_args.kwargs["videos"][0]
        expected = torch.from_numpy(np.stack([np.asarray(frame) for frame in sample["frames"]])).permute(0, 3, 1, 2)
        self.assertTrue(torch.equal(observed, expected))
        text = tokenize.call_args.kwargs.get("text")
        if text is None:
            text = tokenize.call_args.args[0]
        text = text[0] if isinstance(text, list) else text
        self.assertIn(prompt, text)
        offset = 0
        for timestamp in audit["timestamp_text"]:
            position = text.find(timestamp, offset)
            self.assertGreaterEqual(position, offset)
            offset = position + len(timestamp)
        self.assertEqual(sample["frame_indices"], indices)
        self.assertEqual(audit["timestamps"], [i/20 for i in indices])
        self.assertEqual(audit["requested_frames"], sample["requested_frames"])
        self.assertEqual(audit["selected_frames"], count)
        self.assertEqual(audit["processed_frames"], count + (count % 2 if name == "qwen3vl" else 0))
        token_id = processor.video_token_id if name == "qwen3vl" else processor.image_token_id
        self.assertEqual(audit["video_token_count"], inputs["input_ids"][0].tolist().count(token_id))
        self.assertNotIn("video_metadata", inputs)
        self.assertEqual(inputs["input_ids"].dtype, torch.int64)
        if name == "smolvlm2":
            pixels = inputs["pixel_values"][0]
        else:
            t, h, w = inputs["video_grid_thw"][0].tolist()
            # Undo Qwen's spatial/temporal patch layout to check every frame.
            pixels = inputs["pixel_values_videos"].reshape(t, h//2, w//2, 2, 2, 3, 2, 16, 16)
            pixels = pixels.permute(0, 6, 5, 1, 3, 7, 2, 4, 8).reshape(t*2, 3, h*16, w*16)
            if count % 2:
                values.append(values[-1])
        expected_means = torch.tensor([2 * value / 255 - 1 for value in values])
        torch.testing.assert_close(pixels.mean(dim=(1, 2, 3)), expected_means, atol=1e-5, rtol=1e-5)

    def test_qwen_real_processor_even_frames(self):
        self.check_processor("qwen3vl", 4)

    def test_qwen_real_processor_odd_padding(self):
        self.check_processor("qwen3vl", 3)

    def test_smol_real_processor_and_timestamps(self):
        self.check_processor("smolvlm2", 4)

    def test_smol_real_processor_one_frame(self):
        self.check_processor("smolvlm2", 1)

    def test_qwen_numeric_and_all_frames_above_sampling_cap(self):
        for count in (8, 16, 32, 64):
            self.check_processor("qwen3vl", count)
        for count in (3, 65, 769):
            self.check_processor("qwen3vl", count, all_frames=True)

    def test_smol_numeric_and_all_frames_above_sampling_cap(self):
        for count in (8, 16, 32, 64):
            self.check_processor("smolvlm2", count)
        for count in (1, 3, 65):
            self.check_processor("smolvlm2", count, all_frames=True)

    def test_qwen_all_prompt_strategies(self):
        for task in LABELS:
            for strategy in PROMPT_STRATEGIES:
                with self.subTest(task=task, strategy=strategy):
                    self.check_processor("qwen3vl", 4, classification_prompt(task, strategy))

    def test_smol_all_prompt_strategies(self):
        for task in LABELS:
            for strategy in PROMPT_STRATEGIES:
                with self.subTest(task=task, strategy=strategy):
                    self.check_processor("smolvlm2", 4, classification_prompt(task, strategy))

    def test_auto_architecture_mappings_without_weights(self):
        from transformers import AutoModelForImageTextToText, Qwen3VLConfig, SmolVLMConfig
        mapping = AutoModelForImageTextToText._model_mapping
        self.assertEqual(mapping[Qwen3VLConfig].__name__, "Qwen3VLForConditionalGeneration")
        self.assertEqual(mapping[SmolVLMConfig].__name__, "SmolVLMForConditionalGeneration")

    def check_few_shot(self, name, shots, all_target=False):
        import numpy as np
        import torch
        from PIL import Image

        processor = self.make_processor(name)
        samples, values = [], []
        for index in range(shots + 1):
            # Different source timelines and frame counts detect swapped metadata,
            # temporal padding, or treating videos as separate text batch items.
            indices = [0, 17, 43] if index < shots else [0, 19, 37, 63]
            if all_target and index == shots:
                indices = list(range(65))
            fps = 10.0 + index * 10
            colors = [(20 + index * 60 + frame * 10) % 256 for frame in range(len(indices))]
            samples.append({
                "trial_id": f"{index:06d}", "task": next(iter(LABELS)),
                "split": "train" if index < shots else "val", "outcome": index % 4,
                "frames": [Image.new("RGB", (32, 32), (value,)*3) for value in colors],
                "frame_indices": indices, "fps": fps, "total_frames": 65 if all_target and index == shots else 64,
                "requested_frames": "all" if all_target and index == shots else len(indices),
                "timestamps": [i/fps for i in indices],
            })
            values.append(colors)
        target = {key: value for key, value in samples[-1].items() if key != "outcome"}
        prompt = classification_prompt(target["task"], "observation-guided")
        prepare = prepare_qwen3vl_few_shot if name == "qwen3vl" else prepare_smolvlm2_few_shot
        with patch.object(processor.video_processor, "sample_frames", side_effect=AssertionError("resampling forbidden")), \
             patch.object(processor.video_processor, "_preprocess", wraps=processor.video_processor._preprocess) as preprocess, \
             patch.object(processor.tokenizer, "_call_one", wraps=processor.tokenizer._call_one) as tokenize:
            inputs, rendered, audit = prepare(processor, target, prompt, samples[:-1])
        observed = [video for call in preprocess.call_args_list for video in call.kwargs["videos"]]
        self.assertEqual(len(observed), len(samples))
        self.assertEqual([v["trial_id"] for v in audit["videos"]], [s["trial_id"] for s in samples])
        self.assertEqual(inputs["input_ids"].shape[0], 1)
        self.assertNotIn("video_metadata", inputs)
        text = tokenize.call_args.kwargs.get("text", tokenize.call_args.args[0] if tokenize.call_args.args else None)
        text = text[0] if isinstance(text, list) else text
        self.assertEqual(text.count(prompt), shots + 1)
        self.assertEqual(rendered.count(prompt), shots + 1)
        offset, patch_offset = 0, 0
        for index, (original, actual, timing) in enumerate(zip(samples, observed, audit["videos"])):
            expected = torch.from_numpy(np.stack([np.asarray(frame) for frame in original["frames"]])).permute(0, 3, 1, 2)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(timing["frame_indices"], original["frame_indices"])
            self.assertEqual(timing["timestamps"], original["timestamps"])
            self.assertEqual(timing["fps"], original["fps"])
            self.assertEqual(timing["requested_frames"], original["requested_frames"])
            self.assertEqual(timing["selected_frames"], len(original["frames"]))
            self.assertEqual(timing["processed_frames"], len(original["frames"]) + timing["temporal_padding_frames"])
            for timestamp in timing["timestamp_text"]:
                position = text.find(timestamp, offset)
                self.assertGreaterEqual(position, offset)
                offset = position + len(timestamp)
            if name == "qwen3vl":
                t, h, w = inputs["video_grid_thw"][index].tolist()
                pixels = inputs["pixel_values_videos"][patch_offset:patch_offset+t*h*w]
                patch_offset += t*h*w
                pixels = pixels.reshape(t, h//2, w//2, 2, 2, 3, 2, 16, 16)
                pixels = pixels.permute(0, 6, 5, 1, 3, 7, 2, 4, 8).reshape(t*2, 3, h*16, w*16)
                colors = values[index] + ([values[index][-1]] if len(values[index]) % 2 else [])
            else:
                start = sum(len(v) for v in values[:index])
                pixels = inputs["pixel_values"][0, start:start+len(values[index])]
                colors = values[index]
            torch.testing.assert_close(pixels.mean(dim=(1, 2, 3)),
                                       torch.tensor([2 * value / 255 - 1 for value in colors]), atol=1e-5, rtol=1e-5)
        if name == "smolvlm2":
            self.assertEqual(text.count("series of three frames"), shots)
            self.assertEqual(text.count("series of sixty-five frames" if all_target else "series of four frames"), 1)
            self.assertEqual(inputs["pixel_values"].shape[:2], (1, shots*3 + (65 if all_target else 4)))
            self.assertTrue(torch.all(inputs["pixel_attention_mask"] == 1))

    def test_qwen_few_shot_one_and_two_demonstrations(self):
        for shots in (1, 2):
            with self.subTest(shots=shots):
                self.check_few_shot("qwen3vl", shots)

    def test_smol_few_shot_one_and_two_demonstrations(self):
        for shots in (1, 2):
            with self.subTest(shots=shots):
                self.check_few_shot("smolvlm2", shots)

    def test_qwen_all_target_and_independent_demonstrations(self):
        self.check_few_shot("qwen3vl", 2, all_target=True)

    def test_smol_all_target_and_independent_demonstrations(self):
        self.check_few_shot("smolvlm2", 2, all_target=True)
