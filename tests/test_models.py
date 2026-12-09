"""Dependency-free adapter contract tests; these do not verify HF processors."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from evaluation.models import (GENERATION, MODEL_IDS, load_predictor, prepare_qwen3vl,
                               prepare_smolvlm2, prepare_qwen3vl_few_shot,
                               prepare_smolvlm2_few_shot, video_timeline)
from evaluation.labels import LABELS
from evaluation.prompts import PROMPT_STRATEGIES, classification_prompt


class Inputs(dict):
    def convert_to_tensors(self, tensor_type):
        assert tensor_type == "pt"
        assert "video_metadata" not in self
        return self

    def to(self, **kwargs):
        return self


class ModelContractTests(unittest.TestCase):
    def setUp(self):
        self.sample = {"frames": [object() for _ in range(4)], "frame_indices": [0, 6, 12, 19],
                       "fps": 20.0, "total_frames": 20, "timestamps": [0, 0.3, 0.6, 0.95]}

    def test_original_timeline_and_no_mutation(self):
        original_indices = self.sample["frame_indices"].copy()
        timeline = video_timeline(self.sample)
        self.assertEqual(timeline["timestamps"], [0, 0.3, 0.6, 0.95])
        self.assertEqual(timeline["duration"], 1.0)
        timeline["frame_indices"].append(19)
        self.assertEqual(self.sample["frame_indices"], original_indices)

    def test_invalid_timing_rejected(self):
        for change in ({"fps": 0}, {"fps": float("nan")}, {"total_frames": 0},
                       {"frame_indices": [0, 12, 6, 19]}, {"frame_indices": [0, 6, 6, 19]},
                       {"frame_indices": [0, 6, 12, 20]}, {"frames": []}, {"timestamps": [0, 1, 2, 3]}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                video_timeline({**self.sample, **change})

    def processor(self, name, indices=None, bad_count=False, bad_fps=False):
        timing = video_timeline(self.sample)
        metadata = SimpleNamespace(frames_indices=indices or timing["frame_indices"].copy(),
                                   fps=30 if bad_fps else 20.0, total_num_frames=20, duration=1.0)
        if name == "qwen3vl":
            grid = [[99 if bad_count else (len(self.sample["frames"]) + 1) // 2, 2, 2]]
            inputs = Inputs(video_metadata=[metadata], video_grid_thw=SimpleNamespace(tolist=lambda: grid, shape=(1, 3)))
        else:
            inputs = Inputs(video_metadata=[metadata], pixel_values=SimpleNamespace(shape=(1, 99 if bad_count else 4, 3, 32, 32)))
        processor = Mock(return_value=inputs)
        processor.apply_chat_template.return_value = "rendered"
        processor.video_processor.temporal_patch_size = 2
        processor.video_processor.merge_size = 2
        processor.video_token_id = 10
        processor.image_token_id = 11
        processor.image_seq_len = 4
        ids = MagicMock()
        ids.shape = (1, 16)
        ids.__getitem__.return_value.tolist.return_value = (
            [10] * ((len(self.sample["frames"]) + 1) // 2) if name == "qwen3vl" else [11] * 16
        )
        inputs["input_ids"] = ids
        if name == "qwen3vl":
            inputs["pixel_values_videos"] = SimpleNamespace(shape=(grid[0][0]*4, 1536))
        return processor, metadata, timing

    def test_all_frames_contract_and_counts(self):
        self.sample.update(requested_frames="all", total_frames=4, frame_indices=list(range(4)),
                           timestamps=[i/20 for i in range(4)])
        for name, prepare in (("qwen3vl", prepare_qwen3vl), ("smolvlm2", prepare_smolvlm2)):
            processor, metadata, timing = self.processor(name)
            metadata.total_num_frames, metadata.duration = 4, 0.2
            with patch("evaluation.models._video_input", return_value=([0]*4, metadata, timing)):
                _, _, audit = prepare(processor, self.sample, "question")
            self.assertEqual(audit["requested_frames"], "all")
            self.assertEqual((audit["selected_frames"], audit["processed_frames"]), (4, 4))
            self.assertEqual(audit["video_token_count"], 2 if name == "qwen3vl" else 16)
            self.assertFalse(processor.call_args.kwargs["text_kwargs"]["truncation"])

    def test_all_frames_cannot_hide_a_subset(self):
        with self.assertRaisesRegex(ValueError, "every original frame"):
            video_timeline({**self.sample, "requested_frames": "all"})
        with self.assertRaisesRegex(ValueError, "Requested frame count"):
            video_timeline({**self.sample, "requested_frames": 5})

    def test_dropped_visual_tokens_or_patches_rejected(self):
        for name, prepare in (("qwen3vl", prepare_qwen3vl), ("smolvlm2", prepare_smolvlm2)):
            processor, metadata, timing = self.processor(name)
            processor.return_value["input_ids"][0].tolist.return_value = []
            with patch("evaluation.models._video_input", return_value=([0]*4, metadata, timing)), \
                 self.assertRaisesRegex(ValueError, "tokens do not match"):
                prepare(processor, self.sample, "question")
        processor, metadata, timing = self.processor("qwen3vl")
        processor.return_value["pixel_values_videos"].shape = (4, 1536)
        with patch("evaluation.models._video_input", return_value=([0]*4, metadata, timing)), \
             self.assertRaisesRegex(ValueError, "patches do not match"):
            prepare_qwen3vl(processor, self.sample, "question")

    def test_qwen_call_layout_and_original_metadata(self):
        processor, metadata, timing = self.processor("qwen3vl")
        video = [object() for _ in range(4)]
        with patch("evaluation.models._video_input", return_value=(video, metadata, timing)):
            _, rendered, audit = prepare_qwen3vl(processor, self.sample, "question")
        kwargs = processor.call_args.kwargs
        self.assertIs(kwargs["videos"][0], video)
        self.assertIs(kwargs["videos_kwargs"]["video_metadata"][0], metadata)
        self.assertFalse(kwargs["videos_kwargs"]["do_sample_frames"])
        self.assertEqual(kwargs["videos_kwargs"]["return_tensors"], "pt")
        self.assertNotIn("return_tensors", kwargs)
        self.assertFalse(processor.apply_chat_template.call_args.kwargs["tokenize"])
        self.assertEqual(rendered, "rendered")
        self.assertEqual(audit["timestamp_text"], ["<0.1 seconds>", "<0.8 seconds>"])

    def test_smol_call_layout_and_timestamps(self):
        processor, metadata, timing = self.processor("smolvlm2")
        video = [object() for _ in range(4)]
        with patch("evaluation.models._video_input", return_value=(video, metadata, timing)):
            _, _, audit = prepare_smolvlm2(processor, self.sample, "question")
        kwargs = processor.call_args.kwargs
        self.assertIs(kwargs["videos"][0][0], video)
        self.assertFalse(kwargs["videos_kwargs"]["do_sample_frames"])
        self.assertNotIn("fps", kwargs["videos_kwargs"])
        self.assertEqual(audit["timestamp_text"], ["Frame from 00:00:"] * 4)
        self.assertEqual(audit["timestamps"], [0, 0.3, 0.6, 0.95])

    def test_all_prompt_strategies_reach_both_processor_paths(self):
        for name, prepare in (("qwen3vl", prepare_qwen3vl), ("smolvlm2", prepare_smolvlm2)):
            for task in LABELS:
                for strategy in PROMPT_STRATEGIES:
                    with self.subTest(name=name, task=task, strategy=strategy):
                        prompt = classification_prompt(task, strategy)
                        processor, metadata, timing = self.processor(name)
                        processor.apply_chat_template.side_effect = lambda messages, **_: "chat:" + messages[0]["content"][1]["text"]
                        with patch("evaluation.models._video_input", return_value=([0]*4, metadata, timing)):
                            _, rendered, _ = prepare(processor, self.sample, prompt)
                        self.assertEqual(rendered, "chat:" + prompt)
                        self.assertEqual(processor.call_args.kwargs["text"], [rendered])
                        messages = processor.apply_chat_template.call_args.args[0]
                        self.assertEqual(messages, [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}])

    def test_processor_resampling_and_timing_changes_fail(self):
        for name, prepare in (("qwen3vl", prepare_qwen3vl), ("smolvlm2", prepare_smolvlm2)):
            for change in ({"indices": [0, 1, 2, 3]}, {"bad_count": True}, {"bad_fps": True}):
                processor, metadata, timing = self.processor(name, **change)
                with self.subTest(name=name, change=change), patch("evaluation.models._video_input", return_value=([0]*4, metadata, timing)), self.assertRaises(ValueError):
                    prepare(processor, self.sample, "question")

    def test_qwen_odd_padding_is_explicit(self):
        self.sample.update(frames=[object()]*3, frame_indices=[0, 9, 19], timestamps=[0, 0.45, 0.95])
        processor, metadata, timing = self.processor("qwen3vl", indices=[0, 9, 19, 19])
        with patch("evaluation.models._video_input", return_value=([0]*3, metadata, timing)):
            _, _, audit = prepare_qwen3vl(processor, self.sample, "question")
        self.assertEqual(audit["temporal_padding_frames"], 1)
        self.assertEqual((audit["selected_frames"], audit["processed_frames"]), (3, 4))
        self.assertEqual(self.sample["frame_indices"], [0, 9, 19])

    def test_qwen_one_frame_rejected(self):
        processor, metadata, timing = self.processor("qwen3vl")
        with patch("evaluation.models._video_input", return_value=([0], metadata, timing)), self.assertRaisesRegex(ValueError, "at least two"):
            prepare_qwen3vl(processor, self.sample, "question")

    def test_model_selection_and_generated_continuation_contract(self):
        for name, model_type, model_class, processor_class in (
            ("qwen3vl", "qwen3_vl", "Qwen3VLForConditionalGeneration", "Qwen3VLProcessor"),
            ("smolvlm2", "smolvlm", "SmolVLMForConditionalGeneration", "SmolVLMProcessor"),
            ("internvl3", "internvl", "InternVLForConditionalGeneration", "InternVLProcessor"),
        ):
            with self.subTest(name=name):
                # Test doubles verify loader/generation wiring, not checkpoint loads.
                model = type(model_class, (), {})()
                model.to = Mock(return_value=model)
                model.eval = Mock(return_value=model)
                generated = MagicMock()
                model.generate = Mock(return_value=generated)
                model.generation_config = SimpleNamespace(to_dict=lambda: {})
                processor = type(processor_class, (), {})()
                processor.video_processor = type("InternVLVideoProcessor", (), {})()
                processor.image_token_id = 11
                processor.tokenizer = SimpleNamespace(decode=Mock(return_value="input text"))
                processor.batch_decode = Mock(return_value=["drop"])
                config = SimpleNamespace(model_type=model_type, _commit_hash="resolved-revision",
                                         image_token_id=11, vision_config=SimpleNamespace(patch_size=[14, 14]),
                                         downsample_ratio=0.5, vision_feature_select_strategy="default")
                transformers = SimpleNamespace(
                    __version__="4.57.1", AutoConfig=SimpleNamespace(from_pretrained=Mock(return_value=config)),
                    AutoProcessor=SimpleNamespace(from_pretrained=Mock(return_value=processor)),
                    AutoModelForImageTextToText=SimpleNamespace(from_pretrained=Mock(return_value=model)),
                )
                torch = SimpleNamespace(float32="float32", cuda=SimpleNamespace(is_available=lambda: False),
                                        inference_mode=nullcontext, __version__="test",
                                        version=SimpleNamespace(hip=None, cuda=None))
                ids = MagicMock()
                ids.shape = (1, 2)
                ids.__getitem__.return_value.tolist.return_value = [10, 11]
                inputs = Inputs(input_ids=ids, pixel_values=SimpleNamespace(shape=(1, 3, 448, 448)))
                with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                     patch(f"evaluation.models.prepare_{name}", return_value=(inputs, "rendered", {"timestamp_text": [], "frame_token_counts": [256]})) as zero, \
                     patch(f"evaluation.models.prepare_{name}_few_shot", return_value=(inputs, "few rendered", {"timestamp_text": [], "frame_token_counts": [256]})) as few:
                    predict, info = load_predictor(name, local_files_only=True)
                    result = predict(self.sample, "question")
                    zero.assert_called_once_with(processor, self.sample, "question")
                    few.assert_not_called()
                    generated.__getitem__.assert_called_once_with((slice(None), slice(2, None)))
                    examples = [self.sample]
                    few_result = predict(self.sample, "question", demonstrations=examples)
                    few.assert_called_once_with(processor, self.sample, "question", examples)
                    self.assertEqual(few_result["rendered_prompt"], "few rendered")
                    self.assertEqual(zero.call_count, 1)
                    config.text_config = SimpleNamespace(max_position_embeddings=17)
                    model.generate.reset_mock()
                    with self.assertRaisesRegex(ValueError, "context limit.*reduce --frames"):
                        predict(self.sample, "question")
                    model.generate.assert_not_called()
                    config.text_config.max_position_embeddings = 18
                    predict(self.sample, "question")
                loader = transformers.AutoModelForImageTextToText.from_pretrained
                self.assertEqual(loader.call_args.args, (MODEL_IDS[name],))
                self.assertTrue(loader.call_args.kwargs["local_files_only"])
                self.assertEqual(loader.call_args.kwargs["revision"], "resolved-revision")
                self.assertEqual(info["architecture"], model_class)
                self.assertEqual(info["processor"], processor_class)
                model.eval.assert_called_once()
                self.assertEqual({key: model.generate.call_args.kwargs[key] for key in GENERATION}, GENERATION)
                self.assertEqual(result["raw_response"], "drop")
                # These use the real wall clock, unlike the boundary-order tests.
                self.assertGreaterEqual(result["preprocessing_seconds"], 0)
                self.assertGreaterEqual(result["generation_seconds"], 0)
                self.assertGreaterEqual(result["total_seconds"],
                                        result["preprocessing_seconds"] + result["generation_seconds"])
                self.assertIsNone(result["peak_gpu_allocated_bytes"])
                # A new experiment's budget must affect both context checking
                # and generation without mutating the legacy default.
                with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
                     patch(f"evaluation.models.prepare_{name}", return_value=(inputs, "rendered", {"timestamp_text": [], "frame_token_counts": [256]})):
                    longer, longer_info = load_predictor(name, max_new_tokens=192)
                    config.text_config.max_position_embeddings = 193
                    model.generate.reset_mock()
                    with self.assertRaisesRegex(ValueError, "192 generation tokens"):
                        longer(self.sample, "question")
                    model.generate.assert_not_called()
                    config.text_config.max_position_embeddings = 194
                    longer(self.sample, "question")
                    self.assertEqual(model.generate.call_args.kwargs["max_new_tokens"], 192)
                    self.assertEqual(longer_info["generation"]["max_new_tokens"], 192)
                    self.assertEqual(GENERATION["max_new_tokens"], 16)

    def check_few_shot_contract(self, name, shots, bad_metadata=False):
        # Doubles check our adapter's API contract; real CPU tests separately
        # inspect HF preprocessing, image tensors, and native timestamp strings.
        task = next(iter(LABELS))
        target = {**self.sample, "trial_id": "900001", "task": task}
        examples = [{**self.sample, "trial_id": f"{i:06d}", "task": task, "split": "train",
                     "outcome": i, "frames": [f"demo{i}a", f"demo{i}b"],
                     "frame_indices": [0, 19], "fps": 10.0 + i, "timestamps": [0, 19/(10.0+i)]}
                    for i in range(shots)]
        samples = examples + [target]
        prepared = []
        for item in samples:
            timing = video_timeline(item)
            metadata = SimpleNamespace(frames_indices=timing["frame_indices"].copy(),
                                       fps=timing["fps"], total_num_frames=20, duration=timing["duration"])
            prepared.append((item["frames"], metadata, timing))
        if bad_metadata:
            prepared[0][1].frames_indices = [0, 1]

        def tensor(shape, values=None):
            result = MagicMock()
            result.shape = shape
            result.tolist.return_value = values
            return result

        processor = Mock()
        processor.video_token = "<video>"
        processor.video_token_id = 10
        processor.image_token_id = 11
        processor.image_seq_len = 4
        processor.apply_chat_template.side_effect = lambda messages, **kwargs: "".join(
            message["role"] + ":" + "".join("<video>" if item["type"] == "video" else item["text"]
                                            for item in message["content"]) + "\n" for message in messages)
        processor.video_processor.temporal_patch_size = 2
        processor.video_processor.merge_size = 2
        total_frames = sum(len(item["frames"]) for item in samples)
        ids = tensor((1, total_frames * 4))
        if name == "qwen3vl":
            grids = [[len(item["frames"])//2, 2, 2] for item in samples]
            ids.__getitem__.return_value.tolist.return_value = [10] * (total_frames//2)
            processor.return_value = Inputs(
                input_ids=ids, video_metadata=[item[1] for item in prepared],
                video_grid_thw=tensor((len(samples), 3), grids),
                pixel_values_videos=tensor((total_frames * 2, 1536)))
        else:
            ids.__getitem__.return_value.tolist.return_value = [11] * (total_frames * 4)
            processor.tokenizer.return_value = {"input_ids": ids}
            processor.video_processor.side_effect = [
                {"pixel_values": tensor((1, len(video), 3, 32, 32)),
                 "pixel_attention_mask": tensor((1, len(video), 32, 32)), "video_metadata": [metadata]}
                for video, metadata, _ in prepared]
            processor.expand_text_with_video_tokens.side_effect = lambda text, vision: [f"frames:{vision['pixel_values'].shape[1]}"]

        def concatenate(tensors, dim):
            self.assertEqual(dim, 1)
            return tensor((1, sum(t.shape[1] for t in tensors), *tensors[0].shape[2:]))

        prepare = prepare_qwen3vl_few_shot if name == "qwen3vl" else prepare_smolvlm2_few_shot
        with patch("evaluation.models._video_input", side_effect=prepared), patch.dict(sys.modules, {
            "torch": SimpleNamespace(cat=concatenate),
            "transformers.feature_extraction_utils": SimpleNamespace(BatchFeature=Inputs),
        }):
            if bad_metadata:
                with self.assertRaisesRegex(ValueError, "timing or resampled"):
                    prepare(processor, target, "question", examples)
                return
            inputs, rendered, audit = prepare(processor, target, "question", examples)
        self.assertEqual(len(audit["videos"]), shots + 1)
        self.assertEqual([v["trial_id"] for v in audit["videos"]], [s["trial_id"] for s in samples])
        self.assertEqual([v["frame_indices"] for v in audit["videos"]], [s["frame_indices"] for s in samples])
        self.assertEqual([v["fps"] for v in audit["videos"]], [s["fps"] for s in samples])
        self.assertEqual([v["selected_frames"] for v in audit["videos"]], [2]*shots + [4])
        self.assertEqual([v["processed_frames"] for v in audit["videos"]], [2]*shots + [4])
        self.assertEqual(audit["video_token_count"], sum(v["video_token_count"] for v in audit["videos"]))
        self.assertEqual(rendered.count("question"), shots + 1)
        self.assertEqual([m["content"][0]["text"] for m in audit["conversation"] if m["role"] == "assistant"],
                         list(LABELS[task][:shots]))
        self.assertNotIn("video_metadata", inputs)
        if name == "qwen3vl":
            self.assertEqual(processor.call_args.kwargs["videos"], [s["frames"] for s in samples])
            self.assertFalse(processor.call_args.kwargs["videos_kwargs"]["do_sample_frames"])
        else:
            self.assertEqual(processor.video_processor.call_count, shots + 1)
            for call, item in zip(processor.video_processor.call_args_list, samples):
                self.assertEqual(call.kwargs["videos"], [item["frames"]])
                self.assertFalse(call.kwargs["do_sample_frames"])
                self.assertNotIn("fps", call.kwargs)
            self.assertEqual(inputs["pixel_values"].shape[:2], (1, total_frames))
            self.assertEqual(processor.expand_text_with_video_tokens.call_count, shots + 1)

    def test_few_shot_videos_and_labels_stay_in_order(self):
        for name in ("qwen3vl", "smolvlm2"):
            for shots in (1, 2):
                with self.subTest(model=name, shots=shots):
                    self.check_few_shot_contract(name, shots)

    def test_few_shot_rejects_resampled_metadata(self):
        for name in ("qwen3vl", "smolvlm2"):
            with self.subTest(model=name):
                self.check_few_shot_contract(name, 2, bad_metadata=True)
