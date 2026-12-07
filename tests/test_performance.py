"""Timing contracts and saved summaries, without GPUs or model downloads."""

from contextlib import nullcontext
import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from evaluation.evaluate import _write_json, result_metrics, run_evaluation
from evaluation.metrics import classification_metrics
from evaluation.models import load_predictor
from evaluation.performance import PERFORMANCE_FIELDS, performance_metrics


class PerformanceTests(unittest.TestCase):
    def test_statistics_and_csv_strings(self):
        records = [{field: str(value) for field in PERFORMANCE_FIELDS} for value in (1, 2, 3, 4, 5)]
        for field, summary in performance_metrics(iter(records)).items():
            self.assertEqual(summary["count"], 5)
            self.assertEqual(summary["unavailable_count"], 0)
            self.assertEqual(summary["mean"], 3)
            self.assertEqual(summary["median"], 3)
            self.assertAlmostEqual(summary["std"], 2 ** 0.5)
            self.assertEqual((summary["min"], summary["max"]), (1, 5))
            self.assertAlmostEqual(summary["p95"], 4.8)
            self.assertEqual(summary["unit"], "bytes" if field.endswith("bytes") else "seconds")

    def test_empty_legacy_missing_and_singleton(self):
        for records in ([], [{}], [{"peak_gpu_allocated_bytes": ""}], [{"peak_gpu_allocated_bytes": None}]):
            for summary in performance_metrics(records).values():
                self.assertEqual(summary["count"], 0)
                self.assertEqual(summary["unavailable_count"], len(records))
                self.assertTrue(all(summary[key] is None for key in ("mean", "median", "std", "min", "max", "p95")))
        summary = performance_metrics([{}, {"total_seconds": "0"}])["total_seconds"]
        self.assertEqual((summary["count"], summary["unavailable_count"]), (1, 1))
        self.assertTrue(all(summary[key] == 0 for key in ("mean", "median", "std", "min", "max", "p95")))

    def test_invalid_measurements_rejected(self):
        for value in (-1, "nan", "inf", "-inf", "invalid"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                performance_metrics([{"total_seconds": value}])

    def test_historical_records_keep_classification_results(self):
        records = [{"task": "robot to human handover", "expected": "success", "predicted": "invalid"}]
        self.assertEqual(result_metrics(iter(records)), classification_metrics(records))
        self.assertEqual(result_metrics([]), classification_metrics([]))

    def test_saved_measurements_regenerate_after_completion_failure_or_interrupt(self):
        samples = [{"trial_id": f"{i:06d}", "task": "robot to human handover", "outcome": 0} for i in (1, 2)]
        for ending in (None, RuntimeError, KeyboardInterrupt):
            with self.subTest(ending=ending), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "run"
                def predict(sample, prompt):
                    if ending is RuntimeError and sample["trial_id"] == "000002":
                        raise RuntimeError("failed")
                    return {"raw_response": "success", "preprocessing_seconds": 1.0,
                            "generation_seconds": 2.0, "total_seconds": 4.0,
                            "peak_gpu_allocated_bytes": 123456 if sample["trial_id"] == "000002" else None}
                interrupted = False
                def write(path, data):
                    nonlocal interrupted
                    if ending is KeyboardInterrupt and path.name == "metrics.json" and data["overall"]["count"] == 1 and not interrupted:
                        interrupted = True
                        raise KeyboardInterrupt()
                    _write_json(path, data)
                with patch("evaluation.evaluate._write_json", side_effect=write):
                    if ending:
                        with self.assertRaises(ending):
                            run_evaluation(samples, predict, {}, output)
                    else:
                        run_evaluation(samples, predict, {}, output)
                with (output / "predictions.csv").open(newline="") as stream:
                    records = list(csv.DictReader(stream))
                self.assertEqual(len(records), 1 if ending else 2)
                self.assertEqual(records[0]["peak_gpu_allocated_bytes"], "")
                if not ending:
                    self.assertEqual(records[1]["peak_gpu_allocated_bytes"], "123456")
                saved = json.loads((output / "metrics.json").read_text())
                self.assertEqual(saved, result_metrics(records))
                self.assertEqual(saved.pop("performance"), performance_metrics(records))
                self.assertEqual(saved, classification_metrics(records))
                config = json.loads((output / "config.json").read_text())
                self.assertEqual(config["recordings"]["000001"]["total_seconds"], 4.0)
                self.assertEqual(config["status"], {None: "complete", RuntimeError: "failed", KeyboardInterrupt: "interrupted"}[ending])

    def check_prediction_boundaries(self, name, device, memory_failure=None):
        events = []
        def event(label, value=None):
            def call(*args, **kwargs):
                events.append(label)
                return value
            return call
        architecture, processor_name = (
            ("Qwen3VLForConditionalGeneration", "Qwen3VLProcessor") if name == "qwen3vl"
            else ("SmolVLMForConditionalGeneration", "SmolVLMProcessor") if name == "smolvlm2"
            else ("InternVLForConditionalGeneration", "InternVLProcessor")
        )
        model = type(architecture, (), {})()
        model.to = Mock(return_value=model)
        model.eval = Mock()
        model.generation_config = SimpleNamespace(to_dict=lambda: {})
        model.generate = Mock(side_effect=event("generate", MagicMock()))
        processor = type(processor_name, (), {})()
        processor.video_processor = type("InternVLVideoProcessor", (), {})()
        processor.image_token_id = 11
        processor.tokenizer = SimpleNamespace(decode=event("input_decode", "input"))
        processor.batch_decode = event("output_decode", ["success"])
        cuda = SimpleNamespace(
            is_available=lambda: True, is_bf16_supported=lambda: True,
            synchronize=Mock(side_effect=event("sync")),
            reset_peak_memory_stats=Mock(side_effect=event("reset")),
            max_memory_allocated=Mock(side_effect=event("peak", 123456)),
            get_device_name=lambda: "AMD Instinct MI210",
        )
        if memory_failure:
            getattr(cuda, memory_failure).side_effect = RuntimeError("statistics unavailable")
        torch = SimpleNamespace(cuda=cuda, inference_mode=nullcontext, float32="float32",
                                bfloat16="bfloat16", __version__="2.9.1+rocm",
                                version=SimpleNamespace(hip="test-rocm", cuda=None))
        transformers = SimpleNamespace(
            __version__="4.57.1",
            AutoConfig=SimpleNamespace(from_pretrained=lambda *a, **kw: SimpleNamespace(
                model_type={"qwen3vl": "qwen3_vl", "smolvlm2": "smolvlm", "internvl3": "internvl"}[name],
                image_token_id=11, vision_config=SimpleNamespace(patch_size=[14, 14]), downsample_ratio=0.5,
                vision_feature_select_strategy="default")),
            AutoProcessor=SimpleNamespace(from_pretrained=lambda *a, **kw: processor),
            AutoModelForImageTextToText=SimpleNamespace(from_pretrained=lambda *a, **kw: model),
        )
        class Inputs(dict):
            def to(self, **kwargs):
                events.append("transfer")
                return self
        inputs = Inputs(input_ids=MagicMock(), pixel_values=SimpleNamespace(shape=(1, 3, 448, 448)))
        inputs["input_ids"].shape = (1, 2)
        prepared = (inputs, "prompt", {"timestamp_text": [], "frame_token_counts": [256]})
        ticks = iter([10., 12., 15., 16.] * 2)
        def timestamp():
            events.append("clock")
            return next(ticks)
        with patch.dict(sys.modules, {"torch": torch, "transformers": transformers}), \
             patch(f"evaluation.models.prepare_{name}", side_effect=event("prepare", prepared)), \
             patch(f"evaluation.models.prepare_{name}_few_shot", side_effect=event("prepare", prepared)), \
             patch("evaluation.models.time.perf_counter", side_effect=timestamp) as clock:
            predict, info = load_predictor(name, device=device)
            clock.assert_not_called()  # Loading is outside per-recording timing.
            for demonstrations in ((), [{"trial_id": "demo"}]):
                events.clear()
                result = predict({}, "question", demonstrations=demonstrations)
                expected = ["clock", "prepare", "input_decode", "transfer", "clock",
                            "generate", "clock", "output_decode", "clock"]
                if device == "cuda":
                    expected = ["sync"] + ([] if memory_failure == "reset_peak_memory_stats" else ["reset"]) + [
                        "clock", "prepare", "input_decode", "transfer", "sync", "clock",
                        "generate", "sync", "clock", "output_decode", "sync", "clock",
                    ] + ([] if memory_failure else ["peak"])
                self.assertEqual(events, expected)
                self.assertEqual([result[k] for k in PERFORMANCE_FIELDS[:3]], [2., 3., 6.])
                self.assertEqual(result["raw_response"], "success")
                self.assertEqual(result["peak_gpu_allocated_bytes"], 123456 if device == "cuda" and not memory_failure else None)
                if memory_failure:
                    self.assertEqual(result["gpu_memory_unavailable_reason"], "statistics unavailable")
        self.assertEqual(info["hardware"]["backend"], "rocm" if device == "cuda" else "cpu")
        self.assertEqual(info["hardware"]["gpu_name"], "AMD Instinct MI210" if device == "cuda" else None)
        self.assertEqual(info["hardware"]["rocm_version"], "test-rocm")
        self.assertEqual(info["hardware"]["torch_version"], "2.9.1+rocm")
        if device == "cuda":
            self.assertEqual(cuda.reset_peak_memory_stats.call_count, 2)
        else:
            cuda.synchronize.assert_not_called()
            cuda.reset_peak_memory_stats.assert_not_called()
            cuda.max_memory_allocated.assert_not_called()

    def test_cpu_and_rocm_boundaries_all_models_and_modes(self):
        for name in ("qwen3vl", "smolvlm2", "internvl3"):
            for device in ("cpu", "cuda"):
                with self.subTest(name=name, device=device):
                    self.check_prediction_boundaries(name, device)

    def test_unavailable_gpu_statistics_preserve_prediction_and_timing(self):
        for operation in ("reset_peak_memory_stats", "max_memory_allocated"):
            with self.subTest(operation=operation):
                self.check_prediction_boundaries("qwen3vl", "cuda", operation)
