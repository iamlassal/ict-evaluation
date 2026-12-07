"""Metrics and training-only baseline; no NumPy, torch, or model imports."""

from collections import Counter

from evaluation.labels import LABELS, OVERALL_LABELS, outcome_label


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def _scores(pairs, labels):
    columns = [*labels, "invalid"]
    matrix = [[0] * len(columns) for _ in labels]
    distribution = dict.fromkeys(columns, 0)
    tp = fp = tn = fn = invalid_success = invalid_failure = 0
    for expected, predicted in pairs:
        matrix[labels.index(expected)][columns.index(predicted)] += 1
        distribution[predicted] += 1
        if predicted == "invalid":
            if expected == "success":
                invalid_success += 1
            else:
                invalid_failure += 1
                fn += 1
        elif expected == "success":
            if predicted == "success":
                tn += 1
            else:
                fp += 1
        elif predicted == "success":
            fn += 1
        else:
            tp += 1

    per_class = {}
    for index, label in enumerate(labels):
        true_positive = matrix[index][index]
        support = sum(matrix[index])
        predicted_count = distribution[label]
        per_class[label] = {
            "precision": _ratio(true_positive, predicted_count),
            "recall": _ratio(true_positive, support),
            "f1": _ratio(2 * true_positive, predicted_count + support),
            "support": support,
        }
    count = len(pairs)
    return {
        "count": count,
        "accuracy": _ratio(sum(matrix[i][i] for i in range(len(labels))), count),
        "macro_precision": sum(c["precision"] for c in per_class.values()) / len(labels),
        "macro_recall": sum(c["recall"] for c in per_class.values()) / len(labels),
        "macro_f1": sum(c["f1"] for c in per_class.values()) / len(labels),
        "per_class": per_class,
        "confusion_matrix": {"rows": list(labels), "columns": columns, "values": matrix},
        "prediction_distribution": distribution,
        "invalid_count": distribution["invalid"],
        "binary": {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn),
            "invalid_on_success": invalid_success,
            "invalid_on_failure": invalid_failure,
            "accuracy": _ratio(tp + tn, count),
            "coverage": _ratio(count - distribution["invalid"], count),
        },
    }


def classification_metrics(records):
    """Score records containing task, expected label, and normalized predicted label.

    Unknown and direction-incompatible predictions become invalid. Invalids are
    always wrong in multiclass/binary accuracy. Invalids on failures count as FN;
    invalids on successes are abstentions, outside the four binary counts. Thus
    TP+FP+TN+FN+invalid_on_success=N. Detection precision uses TP/(TP+FP),
    recall TP/(TP+FN), F1 2TP/(2TP+FP+FN). All zero denominators yield 0.
    """
    by_task = {task: [] for task in LABELS}
    for record in records:
        task, expected, predicted = record["task"], record["expected"], record["predicted"]
        if task not in LABELS:
            raise ValueError(f"Unknown handover direction: {task!r}")
        if expected not in LABELS[task]:
            raise ValueError(f"Invalid expected label {expected!r} for {task}")
        if predicted not in LABELS[task]:
            predicted = "invalid"
        by_task[task].append((expected, predicted))
    return {
        "overall": _scores([pair for pairs in by_task.values() for pair in pairs], OVERALL_LABELS),
        "by_direction": {task: _scores(pairs, LABELS[task]) for task, pairs in by_task.items()},
    }


def training_majorities(training):
    """Fit direction-specific label predictions using training metadata only."""
    if training.split != "train":
        raise ValueError("The majority baseline must be fitted exclusively on the train split")
    counts = {task: Counter() for task in LABELS}
    for trial in training.trials:
        outcome_label(trial["task"], trial["outcome"])
        counts[trial["task"]][trial["outcome"]] += 1
    return {
        task: outcome_label(task, min(counter, key=lambda outcome: (-counter[outcome], outcome)))
        for task, counter in counts.items() if counter
    }


def majority_baseline(training, targets):
    """Score training majorities; ties choose the lowest outcome ID.

    Inputs are HandoverDataset instances. Target labels are used only for scoring.
    """
    majorities = training_majorities(training)
    records = []
    for trial in targets.trials:
        task = trial["task"]
        if task not in majorities:
            raise ValueError(f"No training examples for handover direction {task!r}")
        predicted = majorities[task]
        expected = outcome_label(task, trial["outcome"])
        records.append({
            "trial_id": trial["trial_id"], "task": task,
            "expected": expected, "predicted": predicted,
            "raw_response": predicted, "correct": predicted == expected,
        })
    return records
