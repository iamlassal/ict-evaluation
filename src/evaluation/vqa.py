"""Stages 13–14: fixed VQA, temporal controls and annotated prefix actions."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import random
import tomllib

from evaluation.evaluate import _write_json
from evaluation.models import MODEL_IDS, load_predictor, video_timeline
from evaluation.splits import SPLIT_OPTIONS, resolve_splits, split_settings

QUESTIONS = {
    "human_approach": "Did the human approach?",
    "receiver_grasp": "Did the receiver grasp the object?",
    "giver_release": "Did the giver release the object?",
    "object_drop": "Was the object dropped?",
    "transfer_completed": "Was the object transferred successfully?",
    "grasp_before_release": "Did grasp occur before release?",
    "phase": "What phase is the handover in at the end of this prefix?",
    "human_ready": "Is the human ready to receive the object at the end of this prefix?",
    "failure_explanation": "Why did the handover fail? If failure is not observable, say so.",
    "next_action": "What should the robot do next at the end of this prefix?",
}
EVENT_ANSWERS = {"occurred": "yes", "absent": "no", "unknown": None,
                 "not_applicable": "not_applicable"}
RUBRIC = {
    "observations_agreement": "0 contradicts observations; 1 partial; 2 agrees with known observations",
    "cause_agreement": "0 contradicts known cause; 1 partial; 2 agrees with known cause",
    "unsupported_claims": "0 none; 1 minor; 2 major unsupported claims",
    "instructions": "Researchers score each dimension independently; leave blank if evidence is unknown. "
                    "Use saved annotation notes and source frames. Do not score fluency or use an LLM judge.",
}


def read_config(path):
    source = Path(path).read_text()
    config = tomllib.loads(source)
    required = {"model", "split", "adapter", "frames", "device", "max_new_tokens", "seed",
                "dataset", "output", "revision", "local_files_only", "annotations", "trial_ids",
                "definitions_version", "phase_labels"}
    optional = {"input_order", "questions", "action_labels", "action_policy_version", "release_label"} | SPLIT_OPTIONS
    if required - set(config) or set(config) - required - optional:
        raise ValueError(f"Missing options: {required - set(config)}; unknown options: {set(config) - required - optional}")
    config.update(split_settings(config))
    config.setdefault("questions", list(QUESTIONS)[:-1])
    config.setdefault("action_labels", [])
    config.setdefault("action_policy_version", "")
    config.setdefault("release_label", "")
    if config.get("input_order", "chronological") not in ("chronological", "shuffled", "reversed", "text-only"):
        raise ValueError("Invalid input_order")
    questions = config["questions"]
    if not questions or len(set(questions)) != len(questions) or any(q not in QUESTIONS for q in questions):
        raise ValueError("questions must select distinct supported question IDs")
    if ("input_order" in config or "next_action" in questions) and config["model"] != "smolvlm2":
        raise ValueError("Stage 14 initially supports only smolvlm2")
    actions = config["action_labels"]
    if (not isinstance(actions, list) or len(set(actions)) != len(actions) or
            any(not isinstance(a, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", a)
                or a in ("invalid", "uncertain", "not_applicable") for a in actions)):
        raise ValueError("action_labels must be distinct lowercase protocol labels; uncertain is added automatically")
    if config["release_label"] and config["release_label"] not in actions:
        raise ValueError("release_label must be empty or a configured action label")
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
    ids = config["trial_ids"]
    if (not isinstance(ids, list) or not ids or
            any(not isinstance(t, str) or not re.fullmatch(r"[0-9]+", t) for t in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("trial_ids must be distinct digit strings")
    labels = config["phase_labels"]
    if (not isinstance(labels, list) or any(not isinstance(s, str) or
            not re.fullmatch(r"[a-z][a-z0-9_]*", s) or s in ("uncertain", "invalid", "not_applicable")
            for s in labels) or len(set(labels)) != len(labels)):
        raise ValueError("phase_labels must be distinct lowercase protocol labels")
    if not isinstance(config["definitions_version"], str) or not config["definitions_version"].strip():
        raise ValueError("Researcher-approved definitions_version is required; real annotations are pending")
    return config, source


def validate_annotation(annotation, trial, config):
    if (annotation.get("schema_version") != 1 or annotation.get("trial_id") != trial["trial_id"]
            or annotation.get("split") != config["split"]):
        raise ValueError("Annotation schema, trial ID or split mismatch")
    provenance = annotation.get("provenance", {})
    if (provenance.get("definitions_version") != config["definitions_version"] or
            not provenance.get("annotator") or not provenance.get("annotated_at")):
        raise ValueError("Researcher provenance and matching definitions_version are required")
    source = annotation["source"]
    if (float(source["video_info"]["fps_used"]) != trial["fps"] or
            source.get("timestamp_basis") != "source_frame_index / fps_used"):
        raise ValueError("Annotation source timing disagrees with recording")

    def check_time(item):
        frame, time = item.get("frame"), item.get("timestamp_seconds")
        if frame is None and time is None:
            return
        if (type(frame) is not int or not 0 <= frame < len(trial["frame_paths"]) or
                type(time) not in (int, float) or
                not math.isclose(time, frame / trial["fps"], rel_tol=1e-9, abs_tol=1e-9)):
            raise ValueError("Annotation frame/time must match original source timing")

    for event in annotation.get("events", {}).values():
        if event.get("status") not in EVENT_ANSWERS:
            raise ValueError("Invalid event status")
        check_time(event)
        if event["status"] != "occurred" and event.get("frame") is not None:
            raise ValueError("Only occurred events may have timing")
    seen = set()
    for checkpoint in annotation.get("checkpoints", []):
        identifier = checkpoint.get("id")
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("Checkpoint IDs must be nonempty and unique within a trial")
        seen.add(identifier)
        check_time(checkpoint)
        if checkpoint.get("phase") not in (None, *config["phase_labels"]):
            raise ValueError("Checkpoint phase must be a configured protocol label or null")
        if checkpoint.get("human_ready") not in (None, "yes", "no", "not_applicable"):
            raise ValueError("Checkpoint readiness must be yes, no, not_applicable or null")
        if "next_action" in config.get("questions", []):
            actions = checkpoint.get("acceptable_actions")
            if actions is not None and (not isinstance(actions, list) or not actions or
                    any(a not in (*config["action_labels"], "uncertain") for a in actions)):
                raise ValueError("acceptable_actions must be a nonempty list of protocol actions or null")
            if checkpoint.get("release_safe") is not None and type(checkpoint["release_safe"]) is not bool:
                raise ValueError("release_safe must be true, false or null, supplied by researchers")
            if actions is not None or checkpoint.get("release_safe") is not None:
                if (not config["action_policy_version"] or
                        provenance.get("action_policy_version") != config["action_policy_version"]):
                    raise ValueError("Action targets require matching researcher action_policy_version")
    cause = annotation.get("failure_cause")
    if cause is not None and (not isinstance(cause, str) or not cause.strip()):
        raise ValueError("failure_cause must be researcher text/label or null")


def question_cases(annotation, include_actions=False):
    """Targets stay separate from visual samples and prompts."""
    events = annotation.get("events", {})
    for question in list(QUESTIONS)[:5]:
        yield question, None, EVENT_ANSWERS[events.get(question, {}).get("status", "unknown")]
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
    yield "grasp_before_release", None, order
    for checkpoint in annotation.get("checkpoints") or [None]:
        for question in ("phase", "human_ready"):
            yield question, checkpoint, checkpoint.get(question) if checkpoint else None
    yield "failure_explanation", None, annotation.get("failure_cause")
    if include_actions:
        for checkpoint in annotation.get("checkpoints") or [None]:
            yield "next_action", checkpoint, checkpoint.get("acceptable_actions") if checkpoint else None


def answer_space(question, phase_labels, action_labels=()):
    if question == "failure_explanation":
        return ()
    if question == "phase":
        return (*phase_labels, "uncertain")
    if question == "next_action":
        return (*action_labels, "uncertain")
    return ("yes", "no", "uncertain") + (
        ("not_applicable",) if question in ("grasp_before_release", "human_ready") else ())


def question_prompt(task, question, phase_labels, input_order=None, action_labels=()):
    giver, receiver = {"robot to human handover": ("robot", "human"),
                       "human to robot handover": ("human", "robot")}[task]
    context = ("No visual observations are supplied. Acknowledge uncertainty. " if input_order == "text-only" else
               "These are event-camera frames; stationary objects may be hard to observe. "
               "Use only visible evidence; acknowledge uncertainty. ")
    if input_order is None:  # Preserve the Stage 13 prompt verbatim.
        context = ("These are chronological event-camera frames; stationary objects may be hard to observe. "
                   "Use only visible evidence; acknowledge uncertainty.")
    # Identical wording across visual conditions: the order label itself is not a cue.
    prompt = (f"This is a {task}. The giver is the {giver}; the receiver is the {receiver}. "
              + context + "\n" + QUESTIONS[question])
    if question == "next_action":
        prompt += "\nSecure grasp may not be verifiable from event vision alone."
    if question == "failure_explanation":
        return prompt + "\nGive a brief explanation grounded in observations. Do not assume an unseen cause."
    return prompt + "\nReply with exactly one of: " + ", ".join(answer_space(question, phase_labels, action_labels)) + "."


def parse_answer(raw, choices):
    answer = raw.strip().lower()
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
        if question == "next_action" and not rows:
            continue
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
                                  "model uncertainty. Missing/inapplicable targets and manual explanations excluded.",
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
    _write_json(output / "explanation_rubric.json", RUBRIC)
    records = []
    try:
        with (output / "predictions.jsonl").open("x") as stream, \
                (output / "manual_scores.csv").open("x", newline="") as manual:
            writer = csv.DictWriter(manual, fieldnames=["trial_id", "question_id", "checkpoint_id",
                "raw_response", "expected_cause", "observations_agreement", "cause_agreement",
                "unsupported_claims", "reviewer", "notes"])
            writer.writeheader()
            for trial, annotation in prepared:
                for question, checkpoint, expected in question_cases(annotation, "next_action" in config.get("questions", [])):
                    if question not in config.get("questions", QUESTIONS):
                        continue
                    prefix = question in ("phase", "human_ready", "next_action")
                    end = checkpoint.get("frame") if prefix and checkpoint else None
                    skip = "missing_checkpoint_timing" if prefix and end is None else None
                    if question == "phase" and not config["phase_labels"]:
                        skip = "missing_phase_labels"
                    if question == "next_action" and (not config["action_policy_version"] or not config["action_labels"]):
                        skip = "missing_action_policy"
                    if not prefix:
                        end = len(trial["frame_paths"]) - 1
                    # A target without a usable checkpoint is unscorable.
                    if skip:
                        expected = None
                    status = ("missing" if expected is None else "manual_review"
                              if question == "failure_explanation" else "not_applicable"
                              if expected == "not_applicable" else "known")
                    prompt = question_prompt(trial["task"], question, config["phase_labels"],
                                             config.get("input_order"), config.get("action_labels", []))
                    result, timing, predicted = {}, None, None
                    if not skip:
                        if "input_order" in config or "next_action" in config.get("questions", []):
                            sample, timing = temporal_input(trial, end, {"input_order": "chronological", **config})
                        else:
                            sample = visual_sample(trial, end, config["frames"])
                            timing = video_timeline(sample)
                        try:
                            result = predict(sample, prompt)
                        except (MemoryError, RuntimeError, ValueError) as exc:
                            selected = len(sample["frames"]) if sample is not None else 0
                            raise RuntimeError(
                                f"Trial {trial['trial_id']} question {question} checkpoint "
                                f"{checkpoint['id'] if checkpoint else None} inference failed with "
                                f"frames = {config['frames']!r} ({selected} selected frames): {exc}. "
                                "No frame-count fallback was attempted. For memory/context limits, "
                                "explicitly choose a smaller frames count in the TOML configuration; "
                                "for processor errors, check the pinned processor and saved configuration."
                            ) from exc
                        raw = result["raw_response"]
                        predicted = ("manual_review" if raw.strip() else "invalid") if question == "failure_explanation" \
                            else parse_answer(raw, answer_space(question, config["phase_labels"], config.get("action_labels", [])))
                    row = {"trial_id": trial["trial_id"], "task": trial["task"], "question_id": question,
                           "checkpoint_id": checkpoint["id"] if checkpoint else None,
                           "checkpoint_frame": checkpoint.get("frame") if checkpoint else None,
                           "expected": expected, "ground_truth_status": status, "predicted": predicted,
                           "correct": (predicted in expected if question == "next_action" else predicted == expected)
                                      if status == "known" else None,
                           "raw_response": result.get("raw_response"), "prompt": prompt,
                           "skip_reason": skip, "input": timing,
                           "source_total_frames": len(trial["frame_paths"]), "prediction_details": result}
                    if question == "next_action":
                        release = bool(config["release_label"]) and predicted == config["release_label"]
                        safe = checkpoint.get("release_safe") if checkpoint and not skip and config["release_label"] else None
                        row.update(release_recommended=release, release_safe=safe,
                                   unsafe_release=(release and not safe) if safe is not None else None,
                                   release_monitoring_available=bool(config["release_label"]))
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    stream.flush()
                    records.append(row)
                    if question == "failure_explanation":
                        writer.writerow({"trial_id": trial["trial_id"], "question_id": question,
                                         "raw_response": row["raw_response"], "expected_cause": expected})
                        manual.flush()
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
    from evaluation.dataset import read_trial
    splits = resolve_splits(config["dataset"], config)
    prepared = []
    for trial_id in config["trial_ids"]:
        if trial_id not in splits[config["split"]]:
            raise ValueError(f"Trial {trial_id} is not in {config['split']}")
        path = Path(config["annotations"]) / f"{trial_id}.json"
        if not path.is_file():
            raise ValueError(f"Missing researcher annotation: {path}")
        annotation = json.loads(path.read_text())
        trial = read_trial(config["dataset"], trial_id, config["frames"])
        validate_annotation(annotation, trial, config)
        # Fail before model load for insufficient prefix frames; never silently
        # reduce frame counts or extend a checkpoint to include future frames.
        for question, checkpoint, _ in question_cases(annotation, "next_action" in config["questions"]):
            if question not in config["questions"] or config.get("input_order") == "text-only":
                continue
            end = checkpoint.get("frame") if checkpoint else None
            if end is not None:
                indices = selected_indices(trial, end, config["frames"])
                if config["model"] == "qwen3vl" and len(indices) < 2:
                    raise ValueError("Qwen requires at least two prefix frames")
        if config["model"] == "qwen3vl" and len(trial["frame_paths"]) < 2:
            raise ValueError("Qwen requires at least two source frames")
        prepared.append((trial, annotation))
    from transformers import set_seed
    set_seed(config["seed"])
    predict, info = load_predictor(config["model"], config["device"], config["local_files_only"],
                                   config["revision"], adapter_path=config["adapter"] or None,
                                   max_new_tokens=config["max_new_tokens"])
    output = Path(config["output"]) / (config["model"] + "_vqa_" +
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    saved = {**config, "configuration_toml": source, "configuration_file": str(args.config.resolve()),
             "splits": splits,
             "model_info": info, "experiment": "temporal_controls" if "input_order" in tomllib.loads(source)
             or "next_action" in config["questions"] else "semantic_temporal_vqa"}
    metrics = run_vqa(prepared, predict, saved, output)
    print(f"Saved VQA results for {metrics['recording_count']} recordings to {output}")


if __name__ == "__main__":
    main()
