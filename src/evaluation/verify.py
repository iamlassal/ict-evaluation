"""Bounded Coder host verification, using the existing evaluator and unittest suite.

Cached checkpoints only by default. No installation, full benchmark, or test-set
inference. A diagnostic/preflight run cannot certify the host.
"""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import traceback
import unittest

# Also support the documented direct-file command without an editable install.
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from evaluation.evaluate import _write_json
from evaluation.labels import LABELS
from evaluation.models import MODEL_IDS
from evaluation.prompts import normalize_response
from evaluation.train import environment_report

LIMITATIONS = [
    "Participant/session isolation remains unverified; available participant IDs are checked, but session identity is not validated.",
    "Different VLM processors expose different temporal information.",
    "All-frame mode may exceed context limits; this check uses two frames per video.",
    "Training-time memory and standalone inference memory are not directly comparable.",
    "One validation recording per inference configuration verifies infrastructure, not scientific model accuracy.",
]


def report_success(report):
    checks = report["checks"]
    return bool(checks) and any(c["required"] for c in checks) and all(
        c["status"] == "passed" for c in checks if c["required"])


def save_report(output, report, finished=False):
    report["status"] = ("passed" if report_success(report) else "failed") if finished else "running"
    report["host_verified"] = finished and report_success(report)
    _write_json(output / "report.json", report)
    lines = [f"Host verification: {report['status']}",
             "Infrastructure verification only; no scientific accuracy claim.",
             f"Git: {json.dumps(report['git'])}",
             f"Environment: {json.dumps(report.get('environment', {}))}",
             f"GPU: {json.dumps(report.get('gpu', {}))}",
             f"Dataset: {json.dumps(report.get('dataset', {}))}",
             f"Real execution counts: {json.dumps(report['counts'])}", ""]
    for check in report["checks"]:
        lines.append(f"{check['status'].upper()}: {check['name']} "
                     f"({'required' if check['required'] else 'optional'}) — {check.get('message', '')}")
        lines.append(f"  log: {check['log']}")
        if check.get("output"):
            lines.append(f"  output: {check['output']}")
    lines.extend(["", *LIMITATIONS, "", f"Structured report: {output / 'report.json'}"])
    (output / "summary.txt").write_text("\n".join(lines) + "\n")


def git_info():
    try:
        def git(*args):
            return subprocess.check_output(["git", "-C", str(ROOT), *args], stderr=subprocess.PIPE, text=True).strip()
        state = git("status", "--porcelain", "--untracked-files=normal")
        return {"revision": git("rev-parse", "HEAD"), "dirty": bool(state), "status": state}
    except (OSError, subprocess.CalledProcessError) as exc:
        return {"revision": None, "dirty": None, "unavailable_reason": str(exc)}


def check_environment(report):
    info = environment_report()
    info.update(python=platform.python_version(), executable=sys.executable)
    report["environment"] = info
    if sys.version_info < (3, 12):
        info["errors"].append("Python >=3.12 is required")
    # Remaining declared dependencies use ranges, unlike the pinned runtime.
    for package, lower, upper in (("numpy", (2, 0), (3,)), ("Pillow", (11,), (14,)),
                                   ("num2words", (0, 5, 14), (0, 6))):
        try:
            found = version(package)
            release = tuple(int(p) for p in found.split("+")[0].split("."))
            info["packages"][package] = found
            if not lower <= release < upper:
                info["errors"].append(f"{package}: incompatible version {found}")
        except (PackageNotFoundError, ValueError) as exc:
            info["packages"][package] = None
            info["errors"].append(f"{package}: {exc}")
    if info["errors"]:
        raise RuntimeError("; ".join(info["errors"]))
    # Native imports are also exercised by the installed unit tests.
    return info


def check_gpu(report, device):
    info = {"rocm_version": None, "cuda_version": None, "torch_runtime_version": None,
            "available": False, "name": None, "free_bytes": None, "total_bytes": None}
    report["gpu"] = info
    import torch

    info.update(rocm_version=torch.version.hip, cuda_version=torch.version.cuda,
                torch_runtime_version=torch.__version__, available=torch.cuda.is_available())
    if device != "cuda" or not info["available"] or not info["rocm_version"]:
        raise RuntimeError("Host certification requires --device cuda and an available ROCm GPU")
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    info.update(name=torch.cuda.get_device_name(), free_bytes=free, total_bytes=total,
                bf16_supported=torch.cuda.is_bf16_supported(),
                architecture=getattr(torch.cuda.get_device_properties(torch.cuda.current_device()), "gcnArchName", None))
    if not 0 < free <= total:
        raise RuntimeError("Invalid GPU available-memory measurement")
    return info


def check_dataset(root, report):
    report["dataset"] = {"root": str(root), "validation_complete": False, "test_inference": False}
    from evaluation.dataset import validate_dataset

    validation = validate_dataset(root, 2)
    info = {key: value for key, value in validation.items() if key != "trials"}
    info.update(root=str(root), split_counts={k: len(v) for k, v in validation["splits"].items()},
                validated_recordings=len(validation["trials"]), validation_complete=True, test_inference=False,
                session_check="unverified")
    report["dataset"] = info
    if any(not ids for ids in validation["splits"].values()):
        raise ValueError("All dataset splits must be nonempty")
    return info


def run_unit_tests(result_path):
    """Worker: preserve unittest output plus machine-readable failure/skip counts."""
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    details = {"tests_run": result.testsRun,
               "failures": [str(test) for test, _ in result.failures],
               "errors": [str(test) for test, _ in result.errors],
               "skipped": [{"test": str(test), "reason": reason} for test, reason in result.skipped]}
    _write_json(Path(result_path), details)
    return 0 if result.testsRun and result.wasSuccessful() and not result.skipped else 1


def run_command(command, log, env):
    # Each child exits before the next checkpoint starts, releasing its GPU memory.
    log.write("Command: " + json.dumps(command) + "\n")
    log.flush()
    result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command exited with status {result.returncode}; see preserved log")


def audit_evaluation(output, dataset_root, model, mode, split, adapter=False):
    """Inspect real evaluator artifacts; processors already enforce native token invariants."""
    from PIL import Image
    from evaluation.dataset import read_trial, uniform_indices

    config = json.loads((output / "config.json").read_text())
    with (output / "predictions.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (config["status"] != "complete" or config["completed"] != 1 or len(rows) != 1
            or config["split"] != split or config["mode"] != mode):
        raise ValueError("Expected exactly one completed prediction in the requested configuration")
    info = config["model_info"]
    if (info["model_id"] != MODEL_IDS[model] or info["device"] != "cuda"
            or info["hardware"]["backend"] != "rocm" or not info.get("revision")):
        raise ValueError("Missing real ROCm checkpoint provenance")
    if adapter and not info.get("adapter"):
        raise ValueError("Adapter was not loaded")
    row = rows[0]
    if row["predicted"] not in LABELS[row["task"]] or normalize_response(row["raw_response"], row["task"]) != row["predicted"]:
        raise ValueError(f"Invalid classification output: {row['raw_response']!r}")
    times = [float(row[key]) for key in ("preprocessing_seconds", "generation_seconds", "total_seconds")]
    if any(not math.isfinite(t) or t <= 0 for t in times) or times[2] + 1e-9 < sum(times[:2]):
        raise ValueError("Missing/inconsistent inference timings")
    if int(row["peak_gpu_allocated_bytes"]) <= 0:
        raise ValueError("Missing GPU memory measurement")
    recording = config["recordings"][row["trial_id"]]
    if not recording["input_ids"] or not recording["model_input_text"] or not recording["rendered_prompt"]:
        raise ValueError("Missing token/prompt audit")
    video = recording["video"]
    demos = config.get("demonstrations", {}).get(row["task"], [])
    if len(demos) != (1 if mode == "few-shot" else 0):
        raise ValueError("Missing real visual demonstration")
    ids = [d["trial_id"] for d in demos] + [row["trial_id"]]
    if len(set(ids)) != len(ids) or any(d["split"] != "train" for d in demos):
        raise ValueError("Demonstration/target isolation failed")
    videos = video.get("videos", [video])
    if len(videos) != len(ids) or not video["tensor_shapes"]:
        raise ValueError("Incomplete video/tensor audit")
    for index, (trial_id, audit) in enumerate(zip(ids, videos)):
        if mode == "few-shot" and (audit["trial_id"] != trial_id or audit["role"] != (
                "target" if index == len(ids)-1 else "demonstration")):
            raise ValueError("Video order/role mismatch")
        source = read_trial(dataset_root, trial_id, 2)
        indices = uniform_indices(len(source["frame_paths"]), 2)
        hashes = []
        for frame_index in indices:
            with Image.open(source["frame_paths"][frame_index]) as frame:
                hashes.append(hashlib.sha256(frame.convert("RGB").tobytes()).hexdigest())
        if (audit["frame_indices"] != indices or audit["fps"] != source["fps"]
                or audit["timestamps"] != [i/source["fps"] for i in indices]
                or audit["frame_sha256"] != hashes or audit["selected_frames"] != 2
                or audit["processed_frames"] != 2 or audit["total_frames"] != len(source["frame_paths"])):
            raise ValueError(f"Source frame/timing audit mismatch for {trial_id}")
        if not 0 < audit["video_token_count"] <= len(recording["input_ids"]):
            raise ValueError("Invalid visual token count")
        if model != "internvl3" and audit["processor_frame_indices"] != indices:
            raise ValueError("Processor changed frame indices")
        if model == "internvl3" and (len(audit["frame_token_counts"]) != 2
                or sum(audit["frame_token_counts"]) != audit["video_token_count"]):
            raise ValueError("InternVL frame token audit mismatch")
    if video["video_token_count"] != sum(v["video_token_count"] for v in videos):
        raise ValueError("Visual token total mismatch")
    return {"target_ids": [row["trial_id"]], "visual_recording_ids": ids, "predictions": 1,
            "checkpoint": info, "frame_and_token_audits": "passed",
            "classification_format": "passed", "accuracy_claim": False}


def collect_counts(output, report):
    """Count completed real predictions even if a later audit/command fails."""
    targets, visual, training, predictions, executions = set(), set(), set(), 0, 0
    for path in output.rglob("predictions.csv"):
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if rows:
            executions += 1
        for row in rows:
            predictions += 1
            targets.add(row["trial_id"])
            visual.add(row["trial_id"])
            visual.update(json.loads(row.get("demonstration_ids") or "[]"))
    for path in output.glob("training-smoke/inputs.jsonl"):
        for line in path.read_text().splitlines():
            training.add(json.loads(line)["trial_id"])
    report["counts"] = {"unique_target_recordings": len(targets), "unique_visual_recordings": len(visual),
                        "completed_predictions": predictions, "checkpoint_executions": executions,
                        "unique_training_recordings": len(training)}


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dataset", type=Path, default=Path("dataset"))
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                     help="CPU is diagnostic only and cannot certify the ROCm host")
    cli.add_argument("--mode", choices=("cached", "allow-downloads"), default="cached")
    cli.add_argument("--output-root", type=Path, default=Path("results/verification"),
                     help="a unique child directory is created for every invocation")
    cli.add_argument("--adapter", type=Path, help="existing SmolVLM2 LoRA adapter")
    cli.add_argument("--training-smoke", action="store_true", help="explicitly run the existing two-update LoRA smoke test")
    cli.add_argument("--preflight-only", action="store_true", help="skip real checkpoint tests; always returns nonzero")
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    args.dataset = args.dataset.resolve()
    args.output_root = args.output_root.resolve()
    # Never write verification artifacts into the read-only dataset tree.
    if args.output_root == args.dataset or args.dataset in args.output_root.parents:
        parser().error("--output-root must be outside the dataset")
    args.output_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-"), dir=args.output_root))
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    if args.mode == "cached":
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    common = ["--dataset", str(args.dataset), "--device", args.device]
    if args.mode == "cached":
        common.append("--local-files-only")
    configurations = [(f"{model}-{mode}", model, mode, "val", False)
                      for model in MODEL_IDS for mode in ("zero-shot", "few-shot")]
    configurations += [("adapter-zero-shot", "smolvlm2", "zero-shot", "val", True),
                       ("adapter-few-shot-val", "smolvlm2", "few-shot", "val", True),
                       ("adapter-few-shot-train", "smolvlm2", "few-shot", "train", True)]
    specs = [(name, True) for name in ("environment", "gpu", "dataset", "unit-tests")]
    specs += [(name, not adapter or args.adapter is not None) for name, _, _, _, adapter in configurations]
    specs.append(("training-smoke", args.training_smoke))
    report = {"schema_version": 1, "git": git_info(), "started_at": datetime.now(timezone.utc).isoformat(),
              "command": [sys.executable, *sys.argv], "mode": args.mode, "limitations": LIMITATIONS,
              "output": str(output), "counts": {}, "checks": [
                  {"name": name, "required": required, "status": "skipped", "message": "not executed",
                   "log": str(output / f"{name}.log")} for name, required in specs]}

    def check(name, action=None, reason=None, artifact=None):
        item = next(c for c in report["checks"] if c["name"] == name)
        if artifact is not None:
            item["output"] = str(artifact)
        print(f"{name}: {reason or 'running'}", flush=True)
        with Path(item["log"]).open("x") as log:
            if reason:
                item.update(status="skipped", message=reason)
                log.write(reason + "\n")
            else:
                try:
                    item["details"] = action(log)
                    item.update(status="passed", message="completed")
                except Exception as exc:
                    traceback.print_exc(file=log)
                    item.update(status="failed", message=f"{type(exc).__name__}: {exc}")
        save_report(output, report)
        return item["status"] == "passed"

    collect_counts(output, report)
    save_report(output, report)
    print(f"Verification artifacts: {output}", flush=True)
    try:
        environment_ok = check("environment", lambda log: check_environment(report))
        gpu_ok = check("gpu", lambda log: check_gpu(report, args.device))
        dataset_ok = check("dataset", lambda log: check_dataset(args.dataset, report))
        test_json = output / "unit-tests.json"
        def tests(log):
            command = [sys.executable, "-c", "from evaluation.verify import run_unit_tests; import sys; "
                       "sys.exit(run_unit_tests(sys.argv[1]))", str(test_json)]
            run_command(command, log, {**env, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
            return json.loads(test_json.read_text())
        tests_ok = check("unit-tests", tests, artifact=test_json)
        ready = environment_ok and gpu_ok and dataset_ok and tests_ok
        for name, model, mode, split, adapter in configurations:
            destination = output / name
            reason = ("No adapter supplied" if adapter and args.adapter is None else
                      "Preflight only; real checkpoint execution omitted" if args.preflight_only else
                      "Prerequisite verification failed" if not ready else None)
            def inference(log):
                command = [sys.executable, "-m", "evaluation.evaluate", *common, "--model", model,
                           "--mode", mode, "--split", split, "--limit", "1", "--frames", "2",
                           "--output", str(destination)]
                if mode == "few-shot":
                    command += ["--shots", "1", "--example-frames", "2"]
                if adapter:
                    command += ["--adapter", str(args.adapter.resolve())]
                try:
                    run_command(command, log, env)
                finally:
                    collect_counts(output, report)
                return audit_evaluation(destination, args.dataset, model, mode, split, adapter)
            check(name, inference, reason, destination)
        def training(log):
            destination = output / "training-smoke"
            try:
                run_command([sys.executable, "-m", "evaluation.train", *common, "--smoke-test",
                             "--output", str(destination)], log, env)
            finally:
                collect_counts(output, report)
            config = json.loads((destination / "config.json").read_text())
            if config["status"] != "complete" or not all(config.get(key) for key in (
                    "reload_verified", "first_backward_verified", "frozen_vision_forward_verified", "first_adapter_update_verified")):
                raise ValueError("Training smoke verification incomplete")
            return {"reload_verified": True, "validation_trial_ids": config["validation_trial_ids"]}
        check("training-smoke", training,
              "Not requested" if not args.training_smoke else "Preflight only" if args.preflight_only else
              "Prerequisite verification failed" if not ready else None, output / "training-smoke")
    except (Exception, KeyboardInterrupt) as exc:
        report["fatal_error"] = f"{type(exc).__name__}: {exc}"
        report["checks"].append({"name": "completion", "required": True, "status": "failed",
                                 "message": report["fatal_error"], "log": str(output / "fatal.log")})
        (output / "fatal.log").write_text(traceback.format_exc())
    finally:
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        save_report(output, report, finished=True)
    print(f"Host verification {report['status']}: {output / 'summary.txt'}", flush=True)
    return 0 if report["host_verified"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
