"""Annotation labels shared by the dataset and dependency-free metrics."""

LABELS = {
    "robot to human handover": ("success", "no_approach", "no_grasp", "drop"),
    "human to robot handover": ("success", "no_approach", "no_release", "drop"),
}
OVERALL_LABELS = ("success", "no_approach", "no_grasp", "no_release", "drop")


def outcome_label(task, outcome):
    if task not in LABELS:
        raise ValueError(f"Unknown handover direction: {task!r}")
    if type(outcome) is not int or outcome not in range(4):
        raise ValueError(f"Invalid outcome {outcome!r}; expected an integer from 0 to 3")
    return LABELS[task][outcome]
