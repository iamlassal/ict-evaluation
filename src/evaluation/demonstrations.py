"""Fixed, class-covering training demonstrations; no model dependencies."""

import random

from evaluation.labels import LABELS, outcome_label


def select_demonstrations(training, targets, shots, seed=42):
    """Select once per direction, excluding every target ID before selection.

    targets contains only trial_id and task; target labels are never consulted.
    Return loaded Dataset samples in a fixed presentation order per direction.
    """
    if training.split != "train":
        raise ValueError("Demonstrations must come exclusively from the train split")
    if type(shots) is not int or shots < 1:
        raise ValueError("shots must be a positive integer")
    split_ids = training.validation["splits"]
    allowed = set(split_ids["train"])
    # Adapter validation deliberately omits test data. Check every loaded
    # held-out split while retaining the positive train-membership requirement.
    held_out = {trial_id for split, ids in split_ids.items() if split != "train" for trial_id in ids}
    excluded = {target["trial_id"] for target in targets}
    tasks = sorted({target["task"] for target in targets})
    for task in tasks:
        if task not in LABELS:
            raise ValueError(f"Unknown handover direction: {task!r}")
    candidates = {task: {outcome: [] for outcome in range(4)} for task in tasks}
    seen = set()
    for index, trial in sorted(enumerate(training.trials), key=lambda pair: pair[1]["trial_id"]):
        trial_id = trial["trial_id"]
        if trial_id not in allowed or trial_id in held_out or trial_id in seen:
            raise ValueError(f"Invalid training demonstration provenance: {trial_id}")
        seen.add(trial_id)
        outcome_label(trial["task"], trial["outcome"])
        if trial_id not in excluded and trial["task"] in candidates:
            candidates[trial["task"]][trial["outcome"]].append(index)
    selections = {}
    for task, buckets in candidates.items():
        available = sum(map(len, buckets.values()))
        if available < shots:
            raise ValueError(f"Insufficient training demonstrations for {task}: requested {shots}, available {available} after excluding targets")
        # Independent direction seeds keep a set stable when other directions
        # are added to an evaluation. No reliance on Python's randomized hash.
        rng = random.Random(f"{seed}:{task}")
        classes = [outcome for outcome, indices in buckets.items() if indices]
        rng.shuffle(classes)
        for indices in buckets.values():
            rng.shuffle(indices)
        selected = []
        while len(selected) < shots:
            for outcome in classes:
                if buckets[outcome] and len(selected) < shots:
                    selected.append(buckets[outcome].pop())
        selections[task] = selected
    # Load only the chosen videos, once, with the training Dataset's frame count.
    return {
        task: [{**training[index], "split": "train"} for index in indices]
        for task, indices in selections.items()
    }


def demonstration_manifest(demonstrations, targets, shots, example_frames):
    """Validate the fixed sets and return JSON-safe labels and source timing."""
    if type(shots) is not int or shots < 1 or type(example_frames) is not int or example_frames < 1:
        raise ValueError("few-shot mode requires positive shots and example_frames")
    target_ids = {target["trial_id"] for target in targets}
    manifest = {}
    for task in sorted({target["task"] for target in targets}):
        examples = demonstrations.get(task, [])
        if len(examples) != shots:
            raise ValueError(f"Expected {shots} fixed training demonstrations for {task}")
        seen = set()
        manifest[task] = []
        for example in examples:
            trial_id = example["trial_id"]
            if example.get("split") != "train" or example["task"] != task:
                raise ValueError(f"Demonstration {trial_id} must be a training example of {task}")
            if trial_id in target_ids or trial_id in seen:
                raise ValueError(f"Demonstration {trial_id} overlaps a target or is duplicated")
            if len(example["frames"]) != example_frames or len(example["frame_indices"]) != example_frames:
                raise ValueError(f"Demonstration {trial_id} does not have {example_frames} frames")
            seen.add(trial_id)
            manifest[task].append({
                "trial_id": trial_id, "split": "train", "task": task,
                "outcome": example["outcome"], "label": outcome_label(task, example["outcome"]),
                **{key: example[key] for key in ("fps", "frame_indices", "timestamps", "total_frames")},
            })
    return manifest
