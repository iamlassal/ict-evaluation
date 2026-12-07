"""Three deterministic classification prompts and conservative normalization."""

import re

from evaluation.labels import LABELS, outcome_label

PROMPT_STRATEGIES = ("minimal", "domain-aware", "observation-guided")


def minimal_prompt(task):
    if task not in LABELS:
        raise ValueError(f"Unknown handover direction: {task!r}")
    interaction = (
        "The robot hands an object to the human."
        if task == "robot to human handover"
        else "The human hands an object to the robot."
    )
    return (
        f"{interaction} Classify the outcome of this {task}.\n"
        f"Valid labels: {', '.join(LABELS[task])}.\n"
        "Respond with exactly one label and no explanation."
    )


def classification_prompt(task, strategy="minimal"):
    """Render from direction alone; no recording, outcome, or model input."""
    if strategy not in PROMPT_STRATEGIES:
        raise ValueError(f"Unknown prompt strategy: {strategy!r}")
    baseline = minimal_prompt(task)
    if strategy == "minimal":
        return baseline
    interaction, labels, instruction = baseline.split("\n")
    if strategy == "domain-aware":
        # TASK.md supplies category names, but no thresholds or precedence rules.
        direction_failure = (
            "no_grasp: The human does not grasp the object."
            if task == "robot to human handover"
            else "no_release: The human does not release the object."
        )
        return (
            f"{interaction}\n"
            "These frames represent brightness-change events rather than conventional RGB video. "
            "Red and green pixels represent different event polarities. "
            "Black regions indicate little or no recorded event activity. "
            "Stationary objects may be difficult to observe.\n"
            "Outcome categories:\n"
            "success: The handover is completed.\n"
            "no_approach: The human does not approach the robot.\n"
            f"{direction_failure}\n"
            "drop: The object is dropped.\n"
            f"{instruction}"
        )
    return (
        f"{interaction}\n{labels}\n"
        "Consider whether the human approaches the robot and interacts with the object; "
        "whether grasping and release occur; whether the object is transferred in the intended direction; "
        "whether the object falls; and whether completion is visibly supported. "
        "Classify based on visual evidence without assuming that the handover completed.\n"
        f"{instruction}"
    )


def few_shot_conversation(sample, prompt, demonstrations):
    """Video/question/answer turns, then an unanswered target video/question.

    Video placeholders correspond to the ordered samples passed to each model
    processor. Every example uses the same direction-specific question.
    """
    if not demonstrations:
        raise ValueError("Few-shot prompting requires at least one visual demonstration")
    messages = []
    seen = {sample["trial_id"]}
    for example in demonstrations:
        trial_id = example["trial_id"]
        if example.get("split") != "train" or example["task"] != sample["task"]:
            raise ValueError("Demonstrations must be training videos with the target direction")
        if trial_id in seen:
            raise ValueError(f"Duplicate or target demonstration: {trial_id}")
        if not example.get("frames"):
            raise ValueError(f"Demonstration {trial_id} has no visual frames")
        seen.add(trial_id)
        messages.append({"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]})
        messages.append({"role": "assistant", "content": [{"type": "text", "text": outcome_label(example["task"], example["outcome"])}]})
    messages.append({"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]})
    return messages


def normalize_response(response, task):
    if task not in LABELS:
        raise ValueError(f"Unknown handover direction: {task!r}")
    # Accept a bare label, case/whitespace differences, and one final period.
    # Never search an explanation for a label or interpret numeric IDs.
    match = re.fullmatch(r"\s*([a-z_]+)\.?\s*", response, flags=re.IGNORECASE)
    label = match[1].lower() if match else "invalid"
    return label if label in LABELS[task] else "invalid"
