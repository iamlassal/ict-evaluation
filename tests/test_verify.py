"""Verification control/report tests: no dataset, checkpoint, GPU or dependencies."""

import contextlib
import csv
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evaluation import verify


class VerificationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_verifier(self, extra=(), failure=None):
        commands = []
        def command(args, log, env):
            commands.append((args, env.copy()))
            log.write("fixture execution log\n")
            if failure and failure(args):
                raise RuntimeError("reproduced child failure")
            if "-c" in args:
                Path(args[-1]).write_text(json.dumps({"tests_run": 5, "skipped": []}))
        with patch.multiple(verify, check_environment=Mock(return_value={}), check_gpu=Mock(return_value={}),
                            check_dataset=Mock(return_value={}), audit_evaluation=Mock(return_value={})), \
             patch.object(verify, "run_command", side_effect=command), \
             contextlib.redirect_stdout(io.StringIO()):
            code = verify.main(["--dataset", str(self.root / "data"), "--output-root", str(self.root / "reports"), *extra])
        path = sorted((self.root / "reports").glob("*/report.json"), key=lambda p: p.stat().st_mtime_ns)[-1]
        return code, json.loads(path.read_text()), commands, path.parent

    def test_required_failed_skipped_or_empty_cannot_pass(self):
        for status in ("failed", "skipped", "running"):
            self.assertFalse(verify.report_success({"checks": [{"required": True, "status": status}]}))
        self.assertFalse(verify.report_success({"checks": []}))
        self.assertFalse(verify.report_success({"checks": [{"required": False, "status": "skipped"}]}))
        self.assertTrue(verify.report_success({"checks": [
            {"required": True, "status": "passed"}, {"required": False, "status": "skipped"}]}))

    def test_default_commands_are_bounded_offline_and_do_not_train(self):
        code, report, commands, output = self.run_verifier()
        self.assertEqual(code, 0)
        self.assertTrue(report["host_verified"])
        evaluations = [args for args, env in commands if "evaluation.evaluate" in args]
        self.assertEqual(len(evaluations), 6)
        for args in evaluations:
            self.assertEqual(args[args.index("--split")+1], "val")
            self.assertEqual(args[args.index("--limit")+1], "1")
            self.assertEqual(args[args.index("--frames")+1], "2")
            self.assertIn("--local-files-only", args)
            self.assertNotIn("--adapter", args)
        self.assertFalse(any("evaluation.train" in args for args, _ in commands))
        self.assertTrue(all(env["HF_HUB_OFFLINE"] == "1" for _, env in commands))
        self.assertIn("Infrastructure verification only", (output / "summary.txt").read_text())

    def test_child_failure_is_reported_nonzero_with_preserved_log(self):
        code, report, _, output = self.run_verifier(failure=lambda args: "qwen3vl" in args)
        self.assertEqual(code, 1)
        self.assertFalse(report["host_verified"])
        failed = [c for c in report["checks"] if c["status"] == "failed"]
        self.assertEqual(len(failed), 2)
        self.assertIn("reproduced child failure", failed[0]["message"])
        self.assertIn("fixture execution log", Path(failed[0]["log"]).read_text())
        self.assertIn("Traceback", Path(failed[0]["log"]).read_text())
        self.assertTrue((output / "summary.txt").is_file())

    def test_failed_units_gate_all_real_execution(self):
        code, report, commands, _ = self.run_verifier(failure=lambda args: "-c" in args)
        self.assertEqual(code, 1)
        self.assertEqual(len(commands), 1)
        self.assertTrue(all(c["status"] == "skipped" for c in report["checks"][4:]))

    def test_preflight_does_not_certify_or_execute_checkpoints(self):
        code, report, commands, _ = self.run_verifier(["--preflight-only", "--training-smoke"])
        self.assertEqual(code, 1)
        self.assertEqual(len(commands), 1)
        self.assertFalse(report["host_verified"])
        self.assertEqual(report["counts"]["checkpoint_executions"], 0)

    def test_requested_training_invokes_only_existing_smoke_and_propagates_failure(self):
        code, report, commands, _ = self.run_verifier(["--training-smoke"],
                                                     failure=lambda args: "evaluation.train" in args)
        self.assertEqual(code, 1)
        training = [args for args, _ in commands if "evaluation.train" in args]
        self.assertEqual(len(training), 1)
        self.assertIn("--smoke-test", training[0])
        self.assertNotIn("--train", training[0])
        check = next(c for c in report["checks"] if c["name"] == "training-smoke")
        self.assertTrue(check["required"])
        self.assertEqual(check["status"], "failed")

    def test_adapter_requested_checks_are_required_and_include_train_val(self):
        code, report, commands, _ = self.run_verifier(["--adapter", str(self.root / "adapter")])
        self.assertEqual(code, 0)
        adapter = [args for args, _ in commands if "--adapter" in args]
        self.assertEqual(len(adapter), 3)
        self.assertEqual([a[a.index("--split")+1] for a in adapter], ["val", "val", "train"])
        self.assertTrue(all(c["required"] for c in report["checks"] if c["name"].startswith("adapter")))
        code, _, _, _ = self.run_verifier(["--adapter", str(self.root / "adapter")],
                                          failure=lambda args: "--adapter" in args)
        self.assertEqual(code, 1)

    def test_download_mode_requires_explicit_selection(self):
        with patch.dict(os.environ, {}, clear=True):
            _, _, commands, _ = self.run_verifier(["--mode", "allow-downloads"])
        for args, env in commands:
            if "evaluation.evaluate" in args:
                self.assertNotIn("--local-files-only", args)
                self.assertNotIn("HF_HUB_OFFLINE", env)

    def test_repeated_runs_preserve_old_outputs(self):
        _, _, _, first = self.run_verifier()
        snapshot = {p.name: p.read_bytes() for p in first.iterdir() if p.is_file()}
        _, _, _, second = self.run_verifier()
        self.assertNotEqual(first, second)
        self.assertEqual(snapshot, {p.name: p.read_bytes() for p in first.iterdir() if p.is_file()})

    def test_output_inside_dataset_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            verify.main(["--dataset", str(self.root), "--output-root", str(self.root / "outputs")])
        self.assertFalse((self.root / "outputs").exists())

    def test_subprocess_returncode_propagates(self):
        with (self.root / "log").open("x") as log, \
             patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=9)), \
             self.assertRaisesRegex(RuntimeError, "status 9"):
            verify.run_command(["python", "fixture"], log, {})

    def test_unit_worker_rejects_skips_failures_and_zero_tests(self):
        for ran, success, skips in ((1, True, [("native", "missing dependency")]),
                                    (1, False, []), (0, True, []), (2, True, [])):
            result = SimpleNamespace(testsRun=ran, failures=[], errors=[], skipped=skips,
                                     wasSuccessful=lambda: success)
            with patch.object(unittest.defaultTestLoader, "discover"), \
                 patch.object(unittest, "TextTestRunner") as runner:
                runner.return_value.run.return_value = result
                code = verify.run_unit_tests(self.root / "units.json")
            self.assertEqual(code, 0 if ran and success and not skips else 1)
            self.assertEqual(json.loads((self.root / "units.json").read_text())["tests_run"], ran)

    def test_counts_include_completed_predictions_from_failed_run(self):
        run = self.root / "partial"
        run.mkdir()
        with (run / "predictions.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["trial_id", "demonstration_ids"])
            writer.writeheader()
            for _ in range(2):
                writer.writerow({"trial_id": "01", "demonstration_ids": '["02"]'})
        report = {}
        verify.collect_counts(self.root, report)
        self.assertEqual(report["counts"], {"unique_target_recordings": 1, "unique_visual_recordings": 2,
                                          "completed_predictions": 2, "checkpoint_executions": 1,
                                          "unique_training_recordings": 0})

    def test_cpu_or_non_rocm_gpu_cannot_certify_host(self):
        for device, hip, available in (("cpu", "6.4", True), ("cuda", None, True), ("cuda", "6.4", False)):
            torch = SimpleNamespace(__version__="2.9.1", version=SimpleNamespace(hip=hip, cuda=None),
                                    cuda=SimpleNamespace(is_available=lambda: available))
            report = {}
            with patch.dict(sys.modules, {"torch": torch}), self.assertRaisesRegex(RuntimeError, "ROCm"):
                verify.check_gpu(report, device)
            self.assertEqual(report["gpu"]["rocm_version"], hip)

    def test_saved_audits_accept_all_models_and_reject_missing_evidence(self):
        task = next(iter(verify.LABELS))
        frame = Mock()
        frame.convert.return_value.tobytes.return_value = b"pixels"
        frame_context = Mock()
        frame_context.__enter__ = Mock(return_value=frame)
        frame_context.__exit__ = Mock(return_value=False)
        image = SimpleNamespace(open=Mock(return_value=frame_context))
        source = {"frame_paths": ["frame0", "frame1"], "fps": 2}
        dataset = SimpleNamespace(read_trial=Mock(return_value=source), uniform_indices=lambda *args: [0, 1])
        timeline = {"frame_indices": [0, 1], "processor_frame_indices": [0, 1], "fps": 2,
                    "timestamps": [0, 0.5], "selected_frames": 2, "processed_frames": 2, "total_frames": 2,
                    "frame_sha256": [hashlib.sha256(b"pixels").hexdigest()]*2,
                    "video_token_count": 2, "frame_token_counts": [1, 1]}
        for model in verify.MODEL_IDS:
            for mode in ("zero-shot", "few-shot"):
                video = {**timeline, "tensor_shapes": {"input_ids": [1, 10]}}
                if mode == "few-shot":
                    video = {"videos": [{**timeline, "trial_id": "01", "role": "demonstration"},
                                        {**timeline, "trial_id": "02", "role": "target"}],
                             "video_token_count": 4, "tensor_shapes": {"input_ids": [1, 10]}}
                config = {"status": "complete", "completed": 1, "split": "val", "mode": mode,
                          "model_info": {"model_id": verify.MODEL_IDS[model], "device": "cuda", "revision": "a"*40,
                                         "hardware": {"backend": "rocm"}},
                          "recordings": {"02": {"input_ids": list(range(10)), "rendered_prompt": "prompt",
                                                "model_input_text": "expanded prompt", "video": video}}}
                if mode == "few-shot":
                    config["demonstrations"] = {task: [{"trial_id": "01", "split": "train"}]}
                row = {"trial_id": "02", "task": task, "predicted": "success", "raw_response": "success",
                       "preprocessing_seconds": 0.1, "generation_seconds": 0.2, "total_seconds": 0.4,
                       "peak_gpu_allocated_bytes": 1000}
                def audit(saved_config, saved_row):
                    (self.root / "config.json").write_text(json.dumps(saved_config))
                    with (self.root / "predictions.csv").open("w", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(saved_row))
                        writer.writeheader()
                        writer.writerow(saved_row)
                    with patch.dict(sys.modules, {"PIL": SimpleNamespace(Image=image), "evaluation.dataset": dataset}):
                        return verify.audit_evaluation(self.root, self.root / "data", model, mode, "val")
                self.assertEqual(audit(config, row)["predictions"], 1)
                for field, value in (("predicted", "invalid"), ("raw_response", "an explanation"),
                                     ("peak_gpu_allocated_bytes", ""), ("peak_gpu_allocated_bytes", 0),
                                     ("total_seconds", 0.01), ("generation_seconds", "nan")):
                    with self.subTest(model=model, mode=mode, field=field), self.assertRaises(ValueError):
                        audit(config, {**row, field: value})
                for field, value in (("frame_sha256", ["wrong"]*2), ("video_token_count", 0),
                                     ("frame_indices", [1, 0]), ("processed_frames", 1)):
                    bad = copy.deepcopy(config)
                    target = bad["recordings"]["02"]["video"]
                    target = target["videos"][-1] if mode == "few-shot" else target
                    target[field] = value
                    with self.subTest(model=model, mode=mode, field=field), self.assertRaises(ValueError):
                        audit(bad, row)

    def test_audit_failure_prevents_success_even_when_evaluator_exits_zero(self):
        with patch.object(verify, "audit_evaluation", side_effect=ValueError("missing GPU memory")), \
             patch.object(verify, "check_environment", return_value={}), \
             patch.object(verify, "check_gpu", return_value={}), \
             patch.object(verify, "check_dataset", return_value={}), \
             patch.object(verify, "run_command"), contextlib.redirect_stdout(io.StringIO()):
            # Supplying the unit worker artifact lets all six evaluator commands
            # exit zero while the saved-evidence audit independently fails.
            original_loads = json.loads
            original_read = Path.read_text
            def read(path, *args, **kwargs):
                return '{"tests_run": 1}' if path.name == "unit-tests.json" else original_read(path, *args, **kwargs)
            with patch.object(Path, "read_text", read):
                code = verify.main(["--dataset", str(self.root / "data"), "--output-root", str(self.root / "reports")])
            report = original_loads(next((self.root / "reports").glob("*/report.json")).read_text())
        self.assertEqual(code, 1)
        self.assertEqual(sum(c["status"] == "failed" for c in report["checks"]), 6)


if __name__ == "__main__":
    unittest.main()
