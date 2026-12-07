"""InternVL adapter contracts plus offline tests of the pinned native processor."""

import importlib.util
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from evaluation.models import (_check_internvl_geometry, _internvl_frame_tokens,
                               prepare_internvl3, prepare_internvl3_few_shot, video_timeline)
from evaluation.labels import LABELS
from evaluation.prompts import PROMPT_STRATEGIES, classification_prompt


class InternVLContractTests(unittest.TestCase):
    def make_fixture(self, counts=(3,), tokens=4, failure=None):
        special = {"<img>": -1, "<IMG_CONTEXT>": -2, "</img>": -3}
        def tensor(shape, data=None):
            result = MagicMock(shape=shape)
            result.__getitem__.return_value.tolist.return_value = data
            return result
        def encode(texts, **kwargs):
            self.assertFalse(kwargs["truncation"])
            self.assertFalse(kwargs["add_special_tokens"])
            ids = [special[p] if p in special else ord(p) for p in
                   re.findall(r"<img>|<IMG_CONTEXT>|</img>|[\s\S]", texts[0])]
            if failure == "retokenize":
                ids.remove(-2)
            return {"input_ids": tensor((1, len(ids)), ids)}
        reverse = {v: k for k, v in special.items()}
        processor = Mock(image_token_id=-2, start_image_token_id=-1, end_image_token_id=-3,
                         image_ids=[-1, -2, -3], image_seq_length=tokens, video_token="<video>")
        processor.tokenizer.side_effect = encode
        processor.tokenizer.decode.side_effect = lambda ids, **kw: "".join(reverse[i] if i in reverse else chr(i) for i in ids)
        processor.apply_chat_template.side_effect = lambda messages, **kw: "".join(
            message["role"] + ": " + "".join("<video>" if c["type"] == "video" else c["text"]
                                             for c in message["content"]) + "\n" for message in messages)
        samples = []
        for i, count in enumerate(counts):
            samples.append({"trial_id": str(i), "task": next(iter(LABELS)), "split": "train",
                            "outcome": i % 4, "frames": [object()] * count,
                            "frame_indices": list(range(count)), "fps": 7.5 + i,
                            "total_frames": count, "requested_frames": "all"})
        prepared = [(s["frames"], object(), video_timeline(s)) for s in samples]
        def process(**kw):
            self.assertEqual(kw["text"], ["<video>"])
            self.assertFalse(kw["videos_kwargs"]["do_sample_frames"])
            self.assertNotIn("images", kw)
            count = len(kw["videos"][0])
            length = tokens - 1 if failure == "tokens" else tokens
            text = "\n".join(f"Frame{i+1}: <img>" + "<IMG_CONTEXT>" * length + "</img>" for i in range(count))
            if failure == "labels":
                text = text.replace("Frame1:", "Frame99:")
            ids = [special[p] if p in special else ord(p) for p in re.findall(r"<img>|<IMG_CONTEXT>|</img>|[\s\S]", text)]
            return {"input_ids": tensor((1, len(ids)), ids),
                    "pixel_values": tensor((count - (failure == "frames"), 3, 56, 56))}
        processor.side_effect = process
        def cat(tensors, dim):
            self.assertEqual(dim, 0)
            return tensor((sum(t.shape[0] for t in tensors), *tensors[0].shape[1:]))
        patches = patch.dict(sys.modules, {
            "torch": SimpleNamespace(cat=cat),
            "transformers.feature_extraction_utils": SimpleNamespace(BatchFeature=dict),
        })
        return processor, samples, prepared, patches

    def test_zero_and_variable_length_few_shot_native_video_contract(self):
        for counts in ((1,), (3,), (65,), (2, 3, 65)):
            for tokens in (4, 9, 256):
                processor, samples, prepared, modules = self.make_fixture(counts, tokens)
                prompt = classification_prompt(samples[-1]["task"], "domain-aware")
                target = {k: v for k, v in samples[-1].items() if k != "outcome"}
                with modules, patch("evaluation.models._video_input", side_effect=prepared):
                    inputs, rendered, audit = prepare_internvl3(processor, target, prompt, samples[:-1])
                videos = audit.get("videos", [audit])
                self.assertEqual([v["processed_frames"] for v in videos], list(counts))
                self.assertEqual([v["frame_token_counts"] for v in videos], [[tokens]*n for n in counts])
                self.assertEqual(audit["video_token_count"], sum(counts)*tokens)
                self.assertEqual(inputs["pixel_values"].shape[0], sum(counts))
                self.assertEqual(rendered.count(prompt), len(counts))
                for sample, video in zip(samples, videos):
                    self.assertEqual(video["timestamps"], [i/sample["fps"] for i in sample["frame_indices"]])
                    self.assertEqual(video["frame_indices"], sample["frame_indices"])
                    self.assertEqual(video["timestamp_text"], [])
                    self.assertFalse(video["processor_returns_video_metadata"])
                for call, (frames, metadata, _) in zip(processor.call_args_list, prepared):
                    self.assertIs(call.kwargs["videos"][0], frames)
                    self.assertIs(call.kwargs["videos_kwargs"]["video_metadata"][0], metadata)

    def test_frame_loss_token_loss_and_bad_labels_fail(self):
        for failure in ("frames", "tokens", "labels", "retokenize"):
            processor, samples, prepared, modules = self.make_fixture(failure=failure)
            with self.subTest(failure=failure), modules, \
                 patch("evaluation.models._video_input", side_effect=prepared), self.assertRaises(ValueError):
                prepare_internvl3(processor, samples[0], "question")

    def test_malformed_token_blocks_fail(self):
        processor, *_ = self.make_fixture()
        for ids in ([-2], [-3], [-1, -3], [-1, -2], [-1, -1, -2, -3], [-1, 50, -3]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                _internvl_frame_tokens(processor, ids)
        self.assertEqual(_internvl_frame_tokens(processor, [50, -1, -2, -2, -3, 51]), [2])

    def test_geometry_uses_processed_shape_and_checkpoint_configuration(self):
        for size, expected in ((56, 4), (84, 9), (448, 256)):
            config = SimpleNamespace(vision_config=SimpleNamespace(patch_size=[14, 14]),
                                     downsample_ratio=0.5, vision_feature_select_strategy="default")
            inputs = {"pixel_values": SimpleNamespace(shape=(3, 3, size, size))}
            audit = {"frame_token_counts": [expected]*3}
            _check_internvl_geometry(inputs, audit, config)
            self.assertEqual(audit["visual_tokens_per_processed_frame"], expected)
            audit["frame_token_counts"][0] += 1
            with self.assertRaisesRegex(ValueError, "disagree"):
                _check_internvl_geometry(inputs, audit, config)
        with self.assertRaisesRegex(ValueError, "geometry"):
            _check_internvl_geometry({"pixel_values": SimpleNamespace(shape=(3, 3, 384, 384))}, audit, config)

    def test_missing_video_placeholder_and_empty_demonstrations_fail(self):
        processor, samples, prepared, modules = self.make_fixture()
        processor.apply_chat_template.side_effect = None
        processor.apply_chat_template.return_value = "no video"
        with modules, self.assertRaisesRegex(ValueError, "placeholders"):
            prepare_internvl3(processor, samples[0], "question")
        with self.assertRaisesRegex(ValueError, "at least one"):
            prepare_internvl3_few_shot(processor, samples[0], "question", [])


DEPENDENCIES_PRESENT = all(importlib.util.find_spec(n) is not None for n in
                           ("torch", "torchvision", "transformers", "numpy", "PIL", "tokenizers"))


@unittest.skipUnless(DEPENDENCIES_PRESENT, "Install project dependencies for native InternVL CPU tests")
class InternVLProcessorTests(unittest.TestCase):
    def make_processor(self, size=56):
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders
        from transformers import InternVLProcessor, GotOcr2ImageProcessorFast, PreTrainedTokenizerFast
        from transformers.models.internvl.video_processing_internvl import InternVLVideoProcessor
        special = ["[UNK]", "[PAD]", "<img>", "</img>", "<IMG_CONTEXT>", "<video>",
                   "<|im_start|>", "<|im_end|>"]
        vocab = {t: i for i, t in enumerate(special + sorted(pre_tokenizers.ByteLevel.alphabet()))}
        backend = Tokenizer(models.BPE(vocab, [], unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
            additional_special_tokens=special[2:], extra_special_tokens={
                "start_image_token": "<img>", "end_image_token": "</img>",
                "context_image_token": "<IMG_CONTEXT>", "video_token": "<video>",
            },
        )
        tokenizer.model_input_names = ["input_ids", "attention_mask"]
        # Local template follows the checkpoint's role/video/text format. Loading
        # the real checkpoint template remains a separate GPU smoke check.
        template = (
            "{% for m in messages %}{{ '<|im_start|>' + m['role'] + '\n' }}"
            "{% for c in m['content'] %}{% if c['type'] == 'video' %}{{ '<video>\n' }}"
            "{% else %}{{ c['text'] }}{% endif %}{% endfor %}{{ '<|im_end|>\n' }}{% endfor %}"
            "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
        )
        return InternVLProcessor(
            image_processor=GotOcr2ImageProcessorFast(), tokenizer=tokenizer,
            video_processor=InternVLVideoProcessor(size={"height": size, "width": size},
                image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225]),
            image_seq_length=(size//28)**2, chat_template=template,
        )

    def check_videos(self, counts, size=56, all_frames=False, prompt="Classify."):
        import numpy as np
        import torch
        from PIL import Image
        processor = self.make_processor(size)
        samples, colors = [], []
        for index, count in enumerate(counts):
            indices = list(range(count)) if all_frames else np.linspace(0, count*3-1, count, dtype=np.int64).tolist()
            values = [(20 + index*50 + i*3) % 256 for i in range(count)]
            colors.extend(values)
            samples.append({"trial_id": str(index), "task": next(iter(LABELS)), "split": "train",
                "outcome": index % 4, "frames": [Image.new("RGB", (40, 32), (v,)*3) for v in values],
                "frame_indices": indices, "fps": 7.5 + index, "total_frames": count if all_frames else count*3,
                "requested_frames": "all" if all_frames else count})
        processor.video_processor.num_frames = 1
        with patch.object(processor.video_processor, "sample_frames", side_effect=AssertionError("resampling")), \
             patch.object(processor.video_processor, "_preprocess", wraps=processor.video_processor._preprocess) as pre:
            inputs, rendered, audit = prepare_internvl3(processor, samples[-1], prompt, samples[:-1])
        observed = [c.kwargs["videos"][0] for c in pre.call_args_list]
        for source, actual in zip(samples, observed):
            expected = torch.from_numpy(np.stack([np.asarray(f) for f in source["frames"]])).permute(0, 3, 1, 2)
            self.assertTrue(torch.equal(actual, expected))
        expected = torch.tensor(colors)[:, None] / 255
        expected = (expected - torch.tensor([0.485, 0.456, 0.406])) / torch.tensor([0.229, 0.224, 0.225])
        torch.testing.assert_close(inputs["pixel_values"].mean(dim=(2, 3)), expected, atol=1e-5, rtol=1e-5)
        self.assertEqual(inputs["pixel_values"].shape, (sum(counts), 3, size, size))
        self.assertEqual(audit["video_token_count"], sum(counts)*(size//28)**2)
        self.assertEqual(inputs["input_ids"][0].tolist().count(processor.image_token_id), audit["video_token_count"])
        self.assertEqual(audit["expanded_prompt"].count(prompt), len(counts))
        self.assertEqual(rendered.count(prompt), len(counts))
        videos = audit.get("videos", [audit])
        for sample, video in zip(samples, videos):
            self.assertEqual(video["timestamps"], [i/sample["fps"] for i in sample["frame_indices"]])
            self.assertEqual(video["frame_token_counts"], [(size//28)**2]*len(sample["frames"]))
        return processor, inputs, audit

    def test_native_numeric_all_and_unequal_length_few_shot(self):
        for count in (1, 3, 8, 16, 32, 64):
            self.check_videos((count,))
        self.check_videos((65,), all_frames=True)
        self.check_videos((2, 3, 65), all_frames=True)

    def test_checkpoint_resolution_and_other_token_counts(self):
        for size in (56, 84, 448):
            self.check_videos((2,), size=size)

    def test_all_prompt_strategies_and_directions(self):
        for task in LABELS:
            for strategy in PROMPT_STRATEGIES:
                self.check_videos((2, 3), prompt=classification_prompt(task, strategy))

    def test_auto_processor_loads_legacy_checkpoint_preprocessing_config(self):
        import tempfile
        from pathlib import Path
        from transformers import AutoProcessor, InternVLConfig
        processor = self.make_processor(448)
        processor.image_processor.size = {"height": 448, "width": 448}
        processor.image_processor.image_mean = [0.485, 0.456, 0.406]
        processor.image_processor.image_std = [0.229, 0.224, 0.225]
        with tempfile.TemporaryDirectory() as directory:
            processor.save_pretrained(directory)
            InternVLConfig(image_token_id=processor.image_token_id).save_pretrained(directory)
            # The selected checkpoint has preprocessor_config.json, without a
            # separate video config. Exercise 4.57.1's native fallback locally.
            (Path(directory) / "video_preprocessor_config.json").unlink()
            loaded = AutoProcessor.from_pretrained(directory, local_files_only=True)
        self.assertEqual(type(loaded).__name__, "InternVLProcessor")
        self.assertEqual(type(loaded.video_processor).__name__, "InternVLVideoProcessor")
        self.assertEqual(loaded.video_processor.size, {"height": 448, "width": 448})
        self.assertEqual(loaded.video_processor.image_mean, [0.485, 0.456, 0.406])
        self.assertEqual(loaded.image_seq_length, 256)

    def test_native_mapping_features_and_generation_without_checkpoint(self):
        import torch
        from transformers import AutoModelForImageTextToText, InternVLConfig
        processor, inputs, audit = self.check_videos((2, 3))
        config = InternVLConfig(
            vision_config={"image_size": [56, 56], "patch_size": [14, 14],
                           "hidden_size": 16, "intermediate_size": 32,
                           "num_hidden_layers": 1, "num_attention_heads": 2},
            text_config={"model_type": "qwen2", "vocab_size": len(processor.tokenizer),
                         "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                         "num_attention_heads": 2, "num_key_value_heads": 1,
                         "max_position_embeddings": 2048},
            image_token_id=processor.image_token_id, image_seq_length=4,
        )
        self.assertEqual(AutoModelForImageTextToText._model_mapping[InternVLConfig].__name__,
                         "InternVLForConditionalGeneration")
        model = AutoModelForImageTextToText.from_config(config, attn_implementation="sdpa").eval()
        _check_internvl_geometry(inputs, audit, config)
        with torch.inference_mode():
            features = model.model.get_image_features(inputs["pixel_values"])
            self.assertEqual(features.shape[:2], (5, 4))
            generated = model.generate(**inputs, max_new_tokens=1, do_sample=False,
                                       pad_token_id=processor.tokenizer.pad_token_id)
        self.assertEqual(generated.shape[1], inputs["input_ids"].shape[1] + 1)
