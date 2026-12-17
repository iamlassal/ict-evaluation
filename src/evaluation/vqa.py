"""Stages 13–14: event VQA and temporal controls."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re
import tomllib

from evaluation.evaluate import _write_json
from evaluation.models import MODEL_IDS, load_predictor, video_timeline
from evaluation.splits import SPLIT_OPTIONS, resolve_splits, split_settings

QUESTIONS = {
    "human_approach": "Did the human approach?",
    "object_presented": "Was the object presented?",
    "receiver_grasp": "Did the receiver grasp the object?",
    "giver_release": "Did the giver release the object?",
    "object_drop": "Was the object dropped?",
    "transfer_completed": "Was the object transferred successfully?",
    "grasp_before_release": "Did grasp occur before release?",
}
EVENT_ANSWERS = {"occurred": "yes", "absent": "no", "unknown": None,
                 "not_applicable": "not_applicable"}
ANSWERS = ("yes", "no", "uncertain", "not_applicable")
MANUAL_STATUSES = {"not_occurred": "absent", "uncertain": "unknown", "unreviewed": "unknown"}


def read_config(path):
    source = Path(path).read_text()
    config = tomllib.loads(source)
    required = {"model", "split", "adapter", "frames", "device", "max_new_tokens", "seed",
                "dataset", "output", "revision", "local_files_only"}
    optional = {"annotations", "input_order", "questions", "trial_ids"} | SPLIT_OPTIONS
    if required - set(config) or set(config) - required - optional:
        raise ValueError(f"Missing options: {required - set(config)}; unknown options: {set(config) - required - optional}")
    config.update(split_settings(config))
    config.setdefault("annotations", str(Path(config["dataset"]) / "annotations"))
    config.setdefault("questions", list(QUESTIONS))
    if config.get("input_order", "chronological") not in ("chronological", "shuffled", "reversed", "text-only"):
        raise ValueError("Invalid input_order")
    questions = config["questions"]
    if not questions or len(set(questions)) != len(questions) or any(q not in QUESTIONS for q in questions):
        raise ValueError("questions must select distinct supported question IDs")
    if "trial_ids" in config:
        ids = config["trial_ids"]
        if (not isinstance(ids, list) or not ids or
                any(not isinstance(i, str) or not re.fullmatch(r"[0-9]+", i) for i in ids) or
                len(set(ids)) != len(ids)):
            raise ValueError("trial_ids must select distinct digit-string trial IDs")
    if "input_order" in config and config["model"] != "smolvlm2":
        raise ValueError("Stage 14 initially supports only smolvlm2")
    for key, choices in (("model", MODEL_IDS), ("split", ("val", "test")),
                         ("device", ("auto", "cpu", "cuda"))):
        if config[key] not in choices:
            raise ValueError(f"Invalid {key}: {config[key]!r}")
    for key, minimum in (("seed", 0), ("max_new_tokens", 1)):
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if config["seed"] >= 2**32 or type(config["local_files_only"]) is not bool:
        raise ValueError("Invalid seed or local_files_only")
    frames = config["frames"]
    if frames != "all" and (type(frames) is not int or frames < (2 if config["model"] == "qwen3vl" else 1)):
        raise ValueError("frames must be positive (>= 2 for Qwen) or 'all'")
    if config["adapter"] and config["model"] != "smolvlm2":
        raise ValueError("Only SmolVLM2 supports the existing adapter")
    return config, source


def load_annotations(config, trial_ids):
    from evaluation.dataset import read_trial

    prepared = []
    for trial_id in trial_ids:
        path = Path(config["annotations"]) / f"{trial_id}.json"
        if not path.is_file():
            continue
        annotation = json.loads(path.read_text())
        if annotation.get("state") != "complete":
            continue
        if annotation.get("schema_version") != 1 or annotation.get("trial_id") != trial_id:
            raise ValueError(f"{path}: annotation schema or trial ID mismatch")
        trial = read_trial(config["dataset"], trial_id, config["frames"])
        if config["model"] == "qwen3vl" and len(trial["frame_paths"]) < 2:
            raise ValueError("Qwen requires at least two source frames")
        for name, event in annotation["events"].items():
            status = event.get("status", "unknown")
            event["status"] = MANUAL_STATUSES.get(status, status)
            if event["status"] not in EVENT_ANSWERS:
                raise ValueError(f"{path}: invalid status {status!r} for {name}")
            frame = event.get("frame")
            if frame is not None and (event["status"] != "occurred" or
                    type(frame) is not int or not 0 <= frame < len(trial["frame_paths"])):
                raise ValueError(f"{path}: invalid event frame {frame!r}")
            event["timestamp_seconds"] = frame / trial["fps"] if frame is not None else None
        prepared.append((trial, annotation))
    if not prepared:
        raise ValueError(f"No completed annotations in the {config['split']} split")
    return prepared


def question_cases(annotation):
    """Targets stay separate from visual samples and prompts."""
    events = annotation.get("events", {})
    for question in QUESTIONS:
        if question != "grasp_before_release":
            yield question, EVENT_ANSWERS[events.get(question, {}).get("status", "unknown")]
    grasp, release = (events.get(key, {}) for key in ("receiver_grasp", "giver_release"))
    statuses = [event.get("status", "unknown") for event in (grasp, release)]
    order = None
    if "not_applicable" in statuses or "absent" in statuses:
        order = "not_applicable"
    elif statuses == ["occurred", "occurred"]:
        a, b = grasp.get("frame"), release.get("frame")
        # Equal source frames cannot resolve sub-frame event order.
        if a is not None and b is not None and a != b:
            order = "yes" if a < b else "no"
    yield "grasp_before_release", order


def question_prompt(task, question, input_order=None):
    giver, receiver = {"robot to human handover": ("robot", "human"),
                       "human to robot handover": ("human", "robot")}[task]
    context = ("Use only the supplied evidence and acknowledge uncertainty. "
               "In event-camera frames, stationary objects may be hard to observe.")
    if input_order is None:
        context = ("These are chronological event-camera frames; stationary objects may be hard to observe. "
                   "Use only visible evidence; acknowledge uncertainty.")
    # Identical wording across visual conditions: the order label itself is not a cue.
    prompt = (f"This is a {task}. The giver is the {giver}; the receiver is the {receiver}. "
              + context + "\n" + QUESTIONS[question])
    return prompt + "\nReply with exactly one of: " + ", ".join(ANSWERS) + "."


def parse_answer(raw, choices):
    answer = raw.strip().lower().removesuffix(".")
    return answer if answer in choices else "invalid"


def selected_indices(trial, end, frames):
    from evaluation.dataset import uniform_indices
    if type(end) is not int or not 0 <= end < len(trial["frame_paths"]):
        raise ValueError("Prefix endpoint must be an original source-frame index")
    return uniform_indices(end + 1, frames)


def visual_sample(trial, end, frames):
    from PIL import Image
    indices = selected_indices(trial, end, frames)
    images = []
    for index in indices:
        with Image.open(trial["frame_paths"][index]) as image:
            images.append(image.convert("RGB"))
    # A prefix starts at source zero, so indices/times remain original. Its
    # duration excludes the future; original recording length is saved outside inference.
    return {"trial_id": trial["trial_id"], "task": trial["task"], "frames": images,
            "frame_indices": indices, "timestamps": [i / trial["fps"] for i in indices],
            "fps": trial["fps"], "total_frames": end + 1, "requested_frames": frames}


def temporal_input(trial, end, config):
    """Sample the prefix before permuting; retain source and presentation separately."""
    if config["input_order"] == "text-only":
        return None, {"input_order": "text-only", "requested_frames": config["frames"],
                      "selected_frames": 0}
    sample = visual_sample(trial, end, config["frames"])
    source = video_timeline(sample)
    order = list(range(len(sample["frames"])))
    if config["input_order"] == "shuffled":
        # Stable per recording/prefix, independent of question and traversal order.
        random.Random(f"{config['seed']}:{trial['trial_id']}:{end}").shuffle(order)
    elif config["input_order"] == "reversed":
        order.reverse()
    # SmolVLM2 permutes pixels only after the ordinary source chronology checks.
    if config["model"] == "smolvlm2":
        sample["presentation_order"] = order
    return sample, {"input_order": config["input_order"], "source": source,
                    "presentation_positions": list(range(len(order))),
                    "presentation_timestamps": source["timestamps"],
                    "presentation_order": order,
                    "presented_source_indices": [source["frame_indices"][i] for i in order],
                    "presented_source_timestamps": [source["timestamps"][i] for i in order]}


def result_metrics(records):
    per_question = {}
    for question in QUESTIONS:
        rows = [row for row in records if row["question_id"] == question]
        known = [row for row in rows if row["ground_truth_status"] == "known"]
        correct = sum(row["correct"] is True for row in known)
        per_question[question] = {
            "count": len(rows), "recording_count": len({row["trial_id"] for row in rows}),
            "scored_count": len(known), "correct_count": correct,
            "accuracy": correct / len(known) if known else None,
            "ground_truth_counts": dict(Counter(row["ground_truth_status"] for row in rows)),
            "invalid_count": sum(row["predicted"] == "invalid" for row in rows),
            "uncertain_count": sum(row["predicted"] == "uncertain" for row in rows),
            "predicted_not_applicable_count": sum(row["predicted"] == "not_applicable" for row in rows),
            "skipped_count": sum(row["skip_reason"] is not None for row in rows),
        }
    return {"recording_count": len({row["trial_id"] for row in records}),
            "denominator_policy": "All known applicable categorical targets, including invalid answers and "
                                  "model uncertainty. Missing/inapplicable targets excluded.",
            "per_question": per_question,
            "release_safety": {
                "monitoring_unavailable_count": sum(row.get("release_monitoring_available") is False for row in records),
                "assessed_count": sum(row.get("release_safe") is not None for row in records),
                "release_recommendation_count": sum(row.get("release_recommended", False) for row in records),
                "unsafe_release_count": sum(row.get("unsafe_release") is True for row in records),
                "release_with_unknown_safety_count": sum(row.get("release_recommended", False) and
                    row.get("release_safe") is None for row in records),
                "policy": "Unsafe only when release is recommended and researcher release_safe is false; unknown stays unscored.",
            }}


def run_vqa(prepared, predict, config, output):
    output = Path(output)
    root = Path(config["dataset"]).resolve()
    if output.resolve() == root or root in output.resolve().parents:
        raise ValueError("Results must be outside the dataset")
    output.mkdir(parents=True, exist_ok=False)
    saved = {**config, "dataset": str(root), "output": str(output.resolve()),
             "annotations": str(Path(config["annotations"]).resolve()),
             "adapter": str(Path(config["adapter"]).resolve()) if config["adapter"] else None,
             "status": "running", "completed": 0, "annotations_snapshot": {
        trial["trial_id"]: annotation for trial, annotation in prepared}}
    _write_json(output / "config.json", saved)
    records = []
    try:
        with (output / "predictions.jsonl").open("x") as stream:
            for trial, annotation in prepared:
                end = len(trial["frame_paths"]) - 1
                for question, expected in question_cases(annotation):
                    if question not in config["questions"]:
                        continue
                    status = ("missing" if expected is None else "not_applicable"
                              if expected == "not_applicable" else "known")
                    prompt = question_prompt(trial["task"], question, config.get("input_order"))
                    if "input_order" in config:
                        sample, timing = temporal_input(trial, end, config)
                    else:
                        sample = visual_sample(trial, end, config["frames"])
                        timing = video_timeline(sample)
                    try:
                        result = predict(sample, prompt)
                    except (MemoryError, RuntimeError, ValueError) as exc:
                        selected = len(sample["frames"]) if sample is not None else 0
                        raise RuntimeError(
                            f"Trial {trial['trial_id']} question {question} inference failed with "
                            f"frames = {config['frames']!r} ({selected} selected frames): {exc}. "
                            "No frame-count fallback was attempted. For memory/context limits, "
                            "explicitly choose a smaller frames count in the TOML configuration; "
                            "for processor errors, check the pinned processor and saved configuration."
                        ) from exc
                    predicted = parse_answer(result["raw_response"], ANSWERS)
                    row = {"trial_id": trial["trial_id"], "task": trial["task"], "question_id": question,
                           "checkpoint_id": None, "checkpoint_frame": None,
                           "expected": expected, "ground_truth_status": status, "predicted": predicted,
                           "correct": predicted == expected if status == "known" else None,
                           "raw_response": result["raw_response"], "prompt": prompt,
                           "skip_reason": None, "input": timing,
                           "source_total_frames": len(trial["frame_paths"]), "prediction_details": result}
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    records.append(row)
        saved["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        saved.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        saved["completed"] = len(records)
        _write_json(output / "metrics.json", result_metrics(records))
        _write_json(output / "config.json", saved)
    return result_metrics(records)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", nargs="?", type=Path, default=Path("vqa.toml"))
    args = cli.parse_args(argv)
    config, source = read_config(args.config)
    splits = resolve_splits(config["dataset"], config)
    split_ids = splits[config["split"]]
    trial_ids = config.get("trial_ids", split_ids)
    for trial_id in trial_ids:
        if trial_id not in split_ids:
            raise ValueError(f"Trial {trial_id} is not in {config['split']}")
    prepared = load_annotations(config, trial_ids)
    if "trial_ids" in config:
        missing = set(trial_ids) - {trial["trial_id"] for trial, _ in prepared}
        if missing:
            raise ValueError(f"Missing completed annotations for: {', '.join(sorted(missing))}")
    from transformers import set_seed
    set_seed(config["seed"])
    predict, info = load_predictor(config["model"], config["device"], config["local_files_only"],
                                   config["revision"], adapter_path=config["adapter"] or None,
                                   max_new_tokens=config["max_new_tokens"])
    output = Path(config["output"]) / (config["model"] + "_vqa_" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    saved = {**config, "configuration_toml": source, "configuration_file": str(args.config.resolve()),
             "splits": splits,
             "model_info": info, "experiment": "temporal_controls" if "input_order" in config
             else "semantic_temporal_vqa"}
    metrics = run_vqa(prepared, predict, saved, output)
    print(f"Saved VQA results for {metrics['recording_count']} recordings to {output}")


if __name__ == "__main__":
    main()
