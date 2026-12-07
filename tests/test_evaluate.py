import csv
import json
from itertools import product
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evaluation.evaluate import _write_json, main, parser, run_evaluation
from evaluation.metrics import classification_metrics
from evaluation.prompts import PROMPT_STRATEGIES, classification_prompt


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "run"
        self.samples = [
            {"trial_id": "000001", "task": "robot to human handover", "outcome": 0},
            {"trial_id": "000002", "task": "human to robot handover", "outcome": 2},
        ]

    def predict(self, sample, prompt):
        self.assertNotIn("outcome", sample)
        response = " SUCCESS.\n" if sample["trial_id"] == "000001" else "no_release"
        return {"raw_response": response, "rendered_prompt": f"<user>{prompt}",
                "model_input_text": prompt, "input_ids": [1, 2],
                "video": {"fps": 20.0, "frame_indices": [0, 19], "timestamps": [0, 0.95]}}

    def test_saved_results_and_metric_regeneration(self):
        metrics = run_evaluation(self.samples, self.predict, {"model": "qwen3vl"}, self.output)
        with (self.output / "predictions.csv").open(newline="") as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(records[0]["trial_id"], "000001")
        self.assertEqual(records[0]["raw_response"], " SUCCESS.\n")
        self.assertEqual(records[0]["predicted"], "success")
        self.assertEqual(records[1]["predicted"], "no_release")
        self.assertEqual(classification_metrics(records), metrics)
        self.assertEqual(json.loads((self.output / "metrics.json").read_text()), metrics)
        config = json.loads((self.output / "config.json").read_text())
        self.assertEqual(config["status"], "complete")
        self.assertEqual(config["completed"], 2)
        self.assertEqual(config["recordings"]["000001"]["video"]["frame_indices"], [0, 19])
        self.assertTrue(config["recordings"]["000002"]["rendered_prompt"])
        self.assertEqual(metrics["overall"]["accuracy"], 1.0)

    def test_raw_ambiguous_response_is_preserved_and_invalid(self):
        raw = 'success, or drop?\n"uncertain"'
        metrics = run_evaluation(self.samples[:1], lambda *_: {"raw_response": raw}, {}, self.output)
        self.assertEqual(metrics["overall"]["invalid_count"], 1)
        with (self.output / "predictions.csv").open(newline="") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["raw_response"], raw)
        self.assertEqual(row["correct"], "False")

    def test_limit_and_no_overwrite(self):
        run_evaluation(self.samples, self.predict, {}, self.output, limit=1)
        before = {p.name: p.read_bytes() for p in self.output.iterdir()}
        with self.assertRaises(FileExistsError):
            run_evaluation(self.samples, self.predict, {"prompt": "domain-aware"}, self.output)
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.output.iterdir()})
        self.assertEqual(json.loads((self.output / "metrics.json").read_text())["overall"]["count"], 1)

    def test_failure_preserves_completed_records(self):
        def fail_second(sample, prompt):
            if sample["trial_id"] == "000002":
                raise RuntimeError("inference failed")
            return self.predict(sample, prompt)
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            run_evaluation(self.samples, fail_second, {}, self.output)
        self.assertEqual(json.loads((self.output / "metrics.json").read_text())["overall"]["count"], 1)
        config = json.loads((self.output / "config.json").read_text())
        self.assertEqual(config["completed"], 1)
        self.assertEqual(config["status"], "failed")
        with (self.output / "predictions.csv").open(newline="") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 1)

    def test_interrupt_before_first_prediction(self):
        def interrupt(*_):
            raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            run_evaluation(self.samples, interrupt, {}, self.output)
        self.assertEqual(json.loads((self.output / "config.json").read_text())["status"], "interrupted")
        self.assertEqual(json.loads((self.output / "metrics.json").read_text())["overall"]["count"], 0)

    def test_interrupt_after_csv_commit_recovers_metrics(self):
        interrupted = False
        def interrupt_metrics(path, data):
            nonlocal interrupted
            if path.name == "metrics.json" and data["overall"]["count"] == 1 and not interrupted:
                interrupted = True
                raise KeyboardInterrupt()
            _write_json(path, data)
        with patch("evaluation.evaluate._write_json", side_effect=interrupt_metrics), self.assertRaises(KeyboardInterrupt):
            run_evaluation(self.samples, self.predict, {}, self.output)
        with (self.output / "predictions.csv").open(newline="") as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual(len(records), 1)
        self.assertEqual(json.loads((self.output / "metrics.json").read_text()), classification_metrics(records))
        config = json.loads((self.output / "config.json").read_text())
        self.assertEqual((config["status"], config["completed"], config["target_count"]), ("interrupted", 1, 2))

    def test_csv_is_visible_before_the_next_inference(self):
        def inspect_second(sample, prompt):
            if sample["trial_id"] == "000002":
                with (self.output / "predictions.csv").open(newline="") as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual([row["trial_id"] for row in rows], ["000001"])
                config = json.loads((self.output / "config.json").read_text())
                self.assertEqual((config["status"], config["completed"]), ("running", 1))
            return self.predict(sample, prompt)
        run_evaluation(self.samples, inspect_second, {}, self.output)

    def test_empty_split_and_invalid_limit(self):
        for samples, limit in (([], None), (self.samples, 0), (self.samples, -1)):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                run_evaluation(samples, self.predict, {}, self.output, limit)
        self.assertFalse(self.output.exists())

    def test_cli_stage2_options(self):
        defaults = parser().parse_args([])
        self.assertEqual((defaults.model, defaults.split, defaults.mode, defaults.prompt, defaults.frames),
                         ("qwen3vl", "val", "zero-shot", "minimal", 16))
        args = parser().parse_args(["--model", "smolvlm2", "--limit", "1", "--local-files-only"])
        self.assertEqual(args.limit, 1)
        self.assertTrue(args.local_files_only)

    def test_cli_temporal_sampling_options(self):
        import contextlib
        import io
        for value in ("1", "8", "16", "32", "64", "73", "all"):
            self.assertEqual(parser().parse_args(["--frames", value]).frames,
                             value if value == "all" else int(value))
        for value in ("0", "-1", "1.5", "ALL", "none"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parser().parse_args(["--frames", value])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser().parse_args(["--example-frames", "all"])

    def test_all_frames_cli_saves_actual_counts(self):
        import contextlib
        import io
        import sys
        from evaluation.models import video_timeline
        samples = [{**row, "frames": [object()]*count, "frame_paths": [object()]*count,
                    "frame_indices": list(range(count)), "fps": 20., "total_frames": count,
                    "requested_frames": "all"} for row, count in zip(self.samples, (3, 5))]
        dataset = type("FixtureDataset", (list,), {})(samples)
        dataset.trials = samples
        dataset.validation = {"participant_check": "incomplete"}
        def predict(sample, prompt):
            return {"raw_response": "success", "video": video_timeline(sample),
                    "preprocessing_seconds": 1., "generation_seconds": 2., "total_seconds": 3.}
        for name in ("qwen3vl", "smolvlm2", "internvl3"):
            output = self.output / name
            with patch.dict(sys.modules, {
                "evaluation.dataset": SimpleNamespace(HandoverDataset=Mock(return_value=dataset)),
                "transformers": SimpleNamespace(set_seed=Mock()),
            }), patch("evaluation.evaluate.load_predictor", return_value=(predict, {})), \
                 contextlib.redirect_stdout(io.StringIO()):
                main(["--model", name, "--frames", "all", "--output", str(output)])
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(config["frames"], "all")
            self.assertEqual(config["sampling"], "numpy.arange(N, dtype=int64)")
            for row, count in zip(samples, (3, 5)):
                timing = config["recordings"][row["trial_id"]]["video"]
                self.assertEqual(timing["requested_frames"], "all")
                self.assertEqual(timing["selected_frames"], count)
                self.assertEqual(timing["timestamps"], [i/20 for i in range(count)])
            self.assertEqual(json.loads((output / "metrics.json").read_text())["performance"]["total_seconds"]["count"], 2)

    def test_inference_capacity_failure_is_actionable_and_saved(self):
        for error in (MemoryError("allocation failed"), RuntimeError("HIP out of memory"),
                      ValueError("context limit exceeded")):
            output = self.output / type(error).__name__
            with self.assertRaisesRegex(RuntimeError, "Trial 000001.*No frame-count fallback.*reduce --shots"):
                run_evaluation(self.samples, Mock(side_effect=error), {"frames": "all"}, output)
            config = json.loads((output / "config.json").read_text())
            self.assertEqual((config["status"], config["completed"]), ("failed", 0))
            self.assertIn(str(error), config["error"])

    def test_qwen_all_single_source_frame_rejected_before_load(self):
        import contextlib
        import io
        import sys
        dataset = type("FixtureDataset", (list,), {})(self.samples[:1])
        dataset.trials = [{**self.samples[0], "frame_paths": [object()]}]
        with patch.dict(sys.modules, {
            "evaluation.dataset": SimpleNamespace(HandoverDataset=Mock(return_value=dataset)),
        }), patch("evaluation.evaluate.load_predictor") as load, \
             contextlib.redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
            main(["--frames", "all", "--output", str(self.output)])
        self.assertIn("000001", error.getvalue())
        self.assertIn("at least two", error.getvalue())
        load.assert_not_called()

    def test_cli_rejects_incompatible_settings(self):
        import contextlib
        import io
        for args in (["--mode", "few-shot"], ["--prompt", "custom"], ["--frames", "0"], ["--shots", "2"],
                     ["--seed", "-1"], ["--seed", "4294967296"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)

    def test_invalid_dataset_prevents_model_load(self):
        import sys
        with patch.dict(sys.modules, {
            "evaluation.dataset": SimpleNamespace(HandoverDataset=Mock(side_effect=ValueError("invalid dataset"))),
            "transformers": SimpleNamespace(set_seed=Mock()),
        }), patch("evaluation.evaluate.load_predictor") as load:
            with self.assertRaisesRegex(ValueError, "invalid dataset"):
                main(["--limit", "1", "--output", str(self.output)])
        load.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_cli_model_selection_and_config_serialization(self):
        import contextlib
        import io
        import sys
        dataset = type("FixtureDataset", (list,), {})(self.samples)
        dataset.trials = self.samples
        dataset.validation = {"participant_check": "incomplete"}
        for name, strategy in product(("qwen3vl", "smolvlm2", "internvl3"), PROMPT_STRATEGIES):
            output = self.output / f"{name}_{strategy}"
            predict = Mock(side_effect=self.predict)
            with patch.dict(sys.modules, {
                "evaluation.dataset": SimpleNamespace(HandoverDataset=Mock(return_value=dataset)),
                "transformers": SimpleNamespace(set_seed=Mock()),
            }), patch("evaluation.evaluate.load_predictor", return_value=(predict, {"model_id": name})) as load, \
                 contextlib.redirect_stdout(io.StringIO()):
                main(["--model", name, "--prompt", strategy, "--limit", "2", "--output", str(output), "--local-files-only"])
            self.assertEqual(load.call_args.args, (name, "auto", True, "main"))
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(config["trial_ids"], ["000001", "000002"])
            self.assertEqual(config["model"], name)
            self.assertEqual(config["prompt"], strategy)
            self.assertFalse(config["generation"]["do_sample"])
            for sample, call in zip(self.samples, predict.call_args_list):
                expected_prompt = classification_prompt(sample["task"], strategy)
                self.assertEqual(call.args[1], expected_prompt)
                self.assertNotIn("outcome", call.args[0])
                saved = config["recordings"][sample["trial_id"]]
                self.assertEqual(saved["prompt"], expected_prompt)
                self.assertEqual(saved["rendered_prompt"], f"<user>{expected_prompt}")

    def test_target_outcome_cannot_change_prompt(self):
        for strategy, sample in product(PROMPT_STRATEGIES, self.samples):
            samples = [{**sample, "trial_id": f"{outcome:06d}", "outcome": outcome} for outcome in range(4)]
            predict = Mock(return_value={"raw_response": "success"})
            output = self.output / strategy / sample["trial_id"]
            run_evaluation(samples, predict, {"prompt": strategy}, output)
            self.assertEqual({call.args[1] for call in predict.call_args_list}, {classification_prompt(sample["task"], strategy)})
            for call in predict.call_args_list:
                self.assertNotIn("outcome", call.args[0])

    def test_unknown_strategy_fails_before_creating_output(self):
        with self.assertRaisesRegex(ValueError, "Unknown prompt strategy"):
            run_evaluation(self.samples, self.predict, {"prompt": "custom"}, self.output)
        self.assertFalse(self.output.exists())

    def test_default_output_names_distinguish_strategies(self):
        import contextlib
        import io
        import sys
        dataset = type("FixtureDataset", (list,), {})(self.samples)
        dataset.trials = self.samples
        dataset.validation = {"participant_check": "incomplete"}
        paths = []
        with patch.dict(sys.modules, {
            "evaluation.dataset": SimpleNamespace(HandoverDataset=Mock(return_value=dataset)),
            "transformers": SimpleNamespace(set_seed=Mock()),
        }), patch("evaluation.evaluate.load_predictor", return_value=(self.predict, {})), \
             patch("evaluation.evaluate.datetime") as clock, \
             patch("evaluation.evaluate.run_evaluation", return_value={"overall": {"count": 1, "accuracy": 1.0, "invalid_count": 0}}) as run, \
             contextlib.redirect_stdout(io.StringIO()):
            clock.now.return_value.strftime.return_value = "fixed-time"
            for strategy in PROMPT_STRATEGIES:
                main(["--prompt", strategy, "--limit", "1"])
                output = run.call_args.args[3]
                self.assertEqual(output.name, f"qwen3vl_zero-shot_{strategy}_val_16frames_fixed-time")
                paths.append(output)
        self.assertEqual(len(set(paths)), 3)

    def test_majority_cli_reuses_training_labels_and_result_writer(self):
        import contextlib
        import io
        import sys
        dataset = type("FixtureDataset", (list,), {})(self.samples)
        dataset.trials = self.samples
        dataset.validation = {"participant_check": "incomplete"}
        training = SimpleNamespace(split="train", trials=[
            {"trial_id": "000010", "task": self.samples[0]["task"], "outcome": 1},
            {"trial_id": "000011", "task": self.samples[1]["task"], "outcome": 3},
        ])
        with patch.dict(sys.modules, {
            "evaluation.dataset": SimpleNamespace(HandoverDataset=Mock(side_effect=[dataset, training])),
            "transformers": None,  # Baseline must not import Transformers.
        }), patch("evaluation.evaluate.load_predictor") as load, contextlib.redirect_stdout(io.StringIO()):
            main(["--model", "majority", "--output", str(self.output)])
        load.assert_not_called()
        with (self.output / "predictions.csv").open(newline="") as stream:
            records = list(csv.DictReader(stream))
        self.assertEqual([r["predicted"] for r in records], ["no_approach", "drop"])
        saved = json.loads((self.output / "config.json").read_text())
        self.assertEqual(saved["model_info"]["training_trial_ids"], ["000010", "000011"])
        self.assertIsNone(saved["prompt"])
        self.assertIsNone(saved["frames"])
        self.assertEqual(saved["generation"], {})
        self.assertTrue(all(r["prompt"] is None for r in saved["recordings"].values()))
        self.assertEqual(json.loads((self.output / "metrics.json").read_text()), classification_metrics(records))

    def test_majority_rejects_model_only_options(self):
        import contextlib
        import io
        for args in (["--mode", "few-shot", "--shots", "2"], ["--prompt", "domain-aware"],
                     ["--device", "cuda"], ["--local-files-only"], ["--revision", "some-commit"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--model", "majority", *args])
