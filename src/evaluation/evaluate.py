"""The single evaluation CLI; metrics reuse the Stage 1 implementation."""

import argparse
import csv
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

from evaluation.labels import outcome_label
from evaluation.demonstrations import demonstration_manifest, select_demonstrations
from evaluation.metrics import classification_metrics, training_majorities
from evaluation.models import GENERATION, MODEL_IDS, load_predictor
from evaluation.performance import PERFORMANCE_FIELDS, performance_metrics
from evaluation.prompts import PROMPT_STRATEGIES, classification_prompt, normalize_response


def _write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def result_metrics(records):
    """Retain classification metrics; add performance when measurements exist."""
    records = list(records)
    metrics = classification_metrics(records)
    if any(record.get(field) not in (None, "") for record in records for field in PERFORMANCE_FIELDS):
        metrics["performance"] = performance_metrics(records)
    return metrics


def run_evaluation(dataset, predict, config, output, limit=None, demonstrations=None, *,
                   prompt_builder=classification_prompt, response_parser=normalize_response):
    """Append completed predictions and keep metrics/config current on failure."""
    if limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError("limit must be a positive integer")
    baseline = config.get("model") == "majority"
    strategy = None if baseline else config.get("prompt", "minimal")
    if not baseline and prompt_builder is classification_prompt and strategy not in PROMPT_STRATEGIES:
        raise ValueError(f"Unknown prompt strategy: {strategy!r}")
    count = min(len(dataset), limit) if limit is not None else len(dataset)
    if not count:
        raise ValueError("The selected evaluation split is empty")
    mode = config.get("mode", "zero-shot")
    if mode not in ("zero-shot", "few-shot"):
        raise ValueError(f"Unknown evaluation mode: {mode!r}")
    if baseline and mode != "zero-shot":
        raise ValueError("The majority baseline does not use few-shot prompting")
    config = dict(config)
    if mode == "few-shot":
        config["demonstrations"] = demonstration_manifest(
            demonstrations or {}, dataset.trials[:count], config.get("shots"), config.get("example_frames"),
        )
    elif demonstrations or config.get("shots") is not None or config.get("example_frames") is not None:
        raise ValueError("Demonstrations, shots and example_frames require few-shot mode")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    config["prompt"] = strategy
    config.update({"status": "running", "completed": 0, "target_count": count, "recordings": {}})
    records = []
    _write_json(output / "config.json", config)
    _write_json(output / "metrics.json", result_metrics(records))
    fields = ["trial_id", "task", "expected", "predicted", "raw_response", "correct"]
    if mode == "few-shot":
        fields.append("demonstration_ids")
    if not baseline:
        fields.extend(PERFORMANCE_FIELDS)
    try:
        with (output / "predictions.csv").open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            stream.flush()
            for index in range(count):
                sample = dataset.trials[index] if baseline else dataset[index]
                prompt = None if baseline else prompt_builder(sample["task"], strategy)
                # Ground truth is used only after inference, never passed to the VLM.
                visual_sample = {key: value for key, value in sample.items() if key != "outcome"}
                try:
                    if mode == "few-shot":
                        examples = demonstrations[sample["task"]]
                        result = predict(visual_sample, prompt, demonstrations=examples)
                    else:
                        result = predict(visual_sample, prompt)
                except (MemoryError, RuntimeError, ValueError) as exc:
                    if baseline:
                        raise
                    raise RuntimeError(
                        f"Trial {sample['trial_id']} inference failed with --frames {config.get('frames')} "
                        f"({len(sample.get('frames', []))} selected target frames): {exc}. "
                        "No frame-count fallback was attempted. For memory/context limits, explicitly "
                        "choose a smaller --frames count or reduce --shots/--example-frames; "
                        "for processor errors, check the pinned processor and saved configuration."
                    ) from exc
                predicted = response_parser(result["raw_response"], sample["task"])
                expected = outcome_label(sample["task"], sample["outcome"])
                record = {
                    "trial_id": sample["trial_id"], "task": sample["task"],
                    "expected": expected, "predicted": predicted,
                    "raw_response": result["raw_response"], "correct": expected == predicted,
                }
                if mode == "few-shot":
                    record["demonstration_ids"] = json.dumps([example["trial_id"] for example in examples])
                if not baseline:
                    record.update({field: result.get(field) for field in PERFORMANCE_FIELDS})
                config["recordings"][sample["trial_id"]] = {
                    "prompt": prompt,
                    **{key: value for key, value in result.items() if key != "raw_response"},
                }
                # Save input provenance before committing the completed CSV row.
                _write_json(output / "config.json", config)
                writer.writerow(record)
                stream.flush()
                records.append(record)
                config["completed"] = len(records)
                _write_json(output / "metrics.json", result_metrics(records))
                _write_json(output / "config.json", config)
        config["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        config["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        config["error"] = f"{type(exc).__name__}: {exc}"
        # CSV is the source of truth if interrupted between a committed row and
        # the JSON updates. The context manager above has closed/flushed it.
        with (output / "predictions.csv").open(newline="") as stream:
            saved_records = list(csv.DictReader(stream))
        config["completed"] = len(saved_records)
        _write_json(output / "metrics.json", result_metrics(saved_records))
        _write_json(output / "config.json", config)
        raise
    _write_json(output / "config.json", config)
    return result_metrics(records)


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def seed_int(value):
    parsed = int(value)
    if not 0 <= parsed < 2**32:
        raise argparse.ArgumentTypeError("seed must be between 0 and 4294967295")
    return parsed


def frame_count(value):
    if value == "all":
        return value
    return positive_int(value)


def parser():
    from evaluation.config import add_config_arguments
    cli = argparse.ArgumentParser(description="Event-camera handover classification",
                                  formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_config_arguments(cli)
    cli.add_argument("--model", choices=(*MODEL_IDS, "majority"), default="qwen3vl", help="VLM or training-majority baseline")
    cli.add_argument("--dataset", type=Path, default=Path("dataset"), help="root containing splits/ and trials/")
    cli.add_argument("--split", choices=("train", "val", "test"), default="val", help="target split; reserve test for final evaluation")
    cli.add_argument("--mode", choices=("zero-shot", "few-shot"), default="zero-shot", help="VLM evaluation mode; majority uses zero-shot")
    cli.add_argument("--prompt", choices=PROMPT_STRATEGIES, default="minimal", help="VLM classification question")
    cli.add_argument("--frames", type=frame_count, default=16, help="positive uniform frame count or 'all' per target (Qwen needs >= 2 source frames)")
    cli.add_argument("--shots", type=positive_int, help="training demonstrations per direction; required in few-shot mode")
    cli.add_argument("--example-frames", type=positive_int, help="frames per demonstration; defaults to 8 in few-shot mode")
    cli.add_argument("--limit", type=positive_int, help="evaluate the first N recordings in split-file order")
    cli.add_argument("--seed", type=seed_int, default=42, help="generation and demonstration-selection seed (0..4294967295)")
    cli.add_argument("--output", type=Path, help="new result directory; default is a timestamped name under results/")
    cli.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto", help="inference device; auto chooses available CUDA, otherwise CPU")
    cli.add_argument("--local-files-only", action="store_true", help="load only cached checkpoint files")
    cli.add_argument("--revision", default="main", help="checkpoint revision; use a saved commit hash to reproduce a run")
    cli.add_argument("--adapter", type=Path, help="Stage 9 SmolVLM2 adapter directory (base revision read from metadata)")
    return cli


def main(argv=None):
    from evaluation.config import parse_config_args
    from evaluation.splits import split_settings
    cli = parser()
    args = parse_config_args(cli, argv)
    baseline = args.model == "majority"
    if args.adapter is not None and args.model != "smolvlm2":
        cli.error("--adapter requires --model smolvlm2")
    if baseline and (args.mode != "zero-shot" or args.prompt != "minimal" or args.device == "cuda"
                     or args.local_files_only or args.revision != "main"):
        cli.error("majority uses training labels only: no few-shot mode, prompt variants, CUDA, or checkpoint options")
    if args.mode == "zero-shot" and (args.shots is not None or args.example_frames is not None):
        cli.error("--shots and --example-frames require --mode few-shot")
    if args.mode == "few-shot":
        if args.shots is None:
            cli.error("--mode few-shot requires --shots")
        if args.example_frames is None:
            args.example_frames = 8
        if args.model == "qwen3vl" and args.example_frames < 2:
            cli.error("Qwen3-VL requires --example-frames >= 2")
    if args.model == "qwen3vl" and args.frames != "all" and args.frames < 2:
        cli.error("Qwen3-VL requires --frames >= 2")
    example_suffix = f"{args.shots}shots_{args.example_frames}exampleframes_" if args.mode == "few-shot" else ""
    run_name = f"majority_{args.split}_" if baseline else (
        f"{args.model}_{args.mode}_{args.prompt}_{args.split}_{args.frames}frames_{example_suffix}"
    )
    output = args.output or Path("results") / (
        run_name + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    if output.exists():
        cli.error(f"Output already exists: {output}; choose a new directory")
    from evaluation.dataset import HandoverDataset

    # Validate data before any checkpoint load or download.
    dataset_options = ({"validation_splits": ("train", "val")}
                       if args.adapter is not None and args.split != "test" else {})
    dataset_options["split_options"] = split_settings(vars(args))
    demonstrations = None
    if args.mode == "few-shot":
        # Validate the requested frame count for each used split. The old
        # all-splits/same-count validation remains unchanged in zero-shot mode.
        required = {split: 1 for split in ("train", "val", "test")}
        required["train"] = args.example_frames
        # 'all' needs only a nonempty target; training still needs enough frames
        # for demonstrations, including when the target split itself is train.
        required[args.split] = max(required[args.split], 1 if args.frames == "all" else args.frames)
        dataset = HandoverDataset(args.dataset, args.split, args.frames, split_frame_counts=required, **dataset_options)
        training = HandoverDataset(args.dataset, "train", args.example_frames, split_frame_counts=required, **dataset_options)
        targets = [{"trial_id": trial["trial_id"], "task": trial["task"]} for trial in dataset.trials[:args.limit]]
        demonstrations = select_demonstrations(training, targets, args.shots, args.seed)
    elif baseline:
        dataset = HandoverDataset(args.dataset, args.split, 1, **dataset_options)
    else:
        dataset = HandoverDataset(args.dataset, args.split, args.frames, **dataset_options)
    if not len(dataset):
        cli.error("The selected evaluation split is empty")
    if args.model == "qwen3vl" and args.frames == "all":
        for trial in dataset.trials[:args.limit]:
            if len(trial["frame_paths"]) < 2:
                cli.error(f"Trial {trial['trial_id']}: Qwen3-VL requires at least two source frames for --frames all")
    if baseline:
        training = HandoverDataset(args.dataset, "train", 1, **dataset_options)
        majorities = training_majorities(training)
        for trial in dataset.trials[:args.limit]:
            if trial["task"] not in majorities:
                raise ValueError(f"No training examples for handover direction {trial['task']!r}")
        def predict(sample, prompt):
            return {"raw_response": majorities[sample["task"]]}
        model_info = {"model_id": None, "baseline": "training_majority", "majorities": majorities,
                      "training_trial_ids": [trial["trial_id"] for trial in training.trials]}
    else:
        from transformers import set_seed
        set_seed(args.seed)
        adapter_options = {"adapter_path": args.adapter} if args.adapter is not None else {}
        predict, model_info = load_predictor(args.model, args.device, args.local_files_only, args.revision, **adapter_options)
    packages = {}
    for package in ("event-handover-eval", "torch", "torchvision", "transformers", "numpy", "Pillow", "num2words",
                    "tokenizers", "safetensors", "huggingface-hub"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = "not installed"
    config = {
        **vars(args), "dataset": str(args.dataset.resolve()), "output": str(output),
        "sampling": "numpy.arange(N, dtype=int64)" if args.frames == "all" else "numpy.linspace(0, N-1, K, dtype=int64)",
        "python": platform.python_version(), "packages": packages,
        "model_info": model_info, "generation": GENERATION,
        "trial_ids": [trial["trial_id"] for trial in dataset.trials[:args.limit]],
        "participant_check": dataset.validation["participant_check"],
        "splits": dataset.validation.get("splits"),
    }
    if args.adapter is not None:
        config["adapter"] = str(args.adapter.resolve())
    if baseline:
        config.update({"prompt": None, "frames": None, "sampling": None, "generation": {}})
    if args.mode == "few-shot":
        metrics = run_evaluation(dataset, predict, config, output, args.limit, demonstrations)
    else:
        metrics = run_evaluation(dataset, predict, config, output, args.limit)
    print(f"Saved {metrics['overall']['count']} predictions to {output}")
    print(f"Accuracy: {metrics['overall']['accuracy']:.3f}; invalid: {metrics['overall']['invalid_count']}")


if __name__ == "__main__":
    main()
