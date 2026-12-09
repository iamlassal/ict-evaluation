"""Read-only split selection, independent of frames, batching and models."""

from collections import Counter
import json
import math
from pathlib import Path
import random
import re

from evaluation.labels import outcome_label

SPLITS = ("train", "val", "test")
SPLIT_OPTIONS = {"split_mode", "split_ratios", "split_seed"}


def split_settings(options=None):
    options = options or {}
    mode = options.get("split_mode", "predefined")
    ratios = options.get("split_ratios", [0.7, 0.15, 0.15])
    seed = options.get("split_seed", 42)
    if mode not in ("predefined", "generated"):
        raise ValueError("split_mode must be predefined or generated")
    if (not isinstance(ratios, (list, tuple)) or len(ratios) != 3
            or any(type(r) not in (int, float) or not math.isfinite(r) or r < 0 for r in ratios)
            or not math.isclose(sum(ratios), 1.0, rel_tol=0, abs_tol=1e-9)):
        raise ValueError("split_ratios must be three finite nonnegative train/val/test ratios summing to 1")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("split_seed must be an integer between 0 and 4294967295")
    return {"split_mode": mode, "split_ratios": list(ratios), "split_seed": seed}


def read_label(root, trial_id):
    path = Path(root) / "trials" / trial_id / "label.json"
    try:
        label = json.loads(path.read_text())
        if not isinstance(label, dict):
            raise ValueError("label.json must contain an object")
        outcome_label(label.get("task"), label.get("outcome"))
        participant = label.get("participant_id")
        if participant is not None:
            if type(participant) not in (str, int) or not str(participant).strip():
                raise ValueError("invalid participant_id")
            label["participant_id"] = str(participant)
        return label
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        raise ValueError(f"Trial {trial_id}: invalid or unreadable label: {exc}") from exc


def read_splits(root, validation_splits=SPLITS):
    if (not validation_splits or len(set(validation_splits)) != len(validation_splits)
            or any(split not in SPLITS for split in validation_splits)):
        raise ValueError("validation_splits must contain distinct known split names")
    splits = {}
    for split in validation_splits:
        path = Path(root) / "splits" / f"{split}.txt"
        try:
            ids = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"Cannot read split file {path}: {exc}") from exc
        for trial_id in ids:
            if not re.fullmatch(r"[0-9]+", trial_id):
                raise ValueError(f"{path}: invalid trial ID {trial_id!r}; expected digits")
        duplicates = [key for key, count in Counter(ids).items() if count > 1]
        if duplicates:
            raise ValueError(f"{path}: duplicate trial IDs: {duplicates}")
        for other, other_ids in splits.items():
            overlap = sorted(set(ids) & set(other_ids))
            if overlap:
                raise ValueError(f"Split overlap between {other} and {split}: {overlap}")
        splits[split] = ids
    return splits


def generate_splits(root, ratios, seed):
    """Greedily balance joint direction/outcome counts, keeping participants whole.

    Largest groups go first; a local RNG resolves equal sizes and score ties.
    Missing participants are singleton trials. Ratios/stratification are approximate
    when groups are indivisible or strata are scarce; isolation takes precedence.
    Only labels are read, including labels destined for the held-out test split.
    """
    split_settings({"split_ratios": ratios, "split_seed": seed})
    path = Path(root) / "trials"
    if not path.is_dir():
        raise ValueError(f"Missing trials directory: {path}")
    groups, totals = {}, Counter()
    for trial in sorted(p for p in path.iterdir() if p.is_dir()):
        if not re.fullmatch(r"[0-9]+", trial.name):
            raise ValueError(f"Invalid trial ID {trial.name!r}; expected digits")
        label = read_label(root, trial.name)
        stratum = (label["task"], label["outcome"])
        participant = label.get("participant_id")
        key = ("participant", participant) if participant is not None else ("trial", trial.name)
        groups.setdefault(key, []).append((trial.name, stratum))
        totals[stratum] += 1
    active = [s for s, ratio in zip(SPLITS, ratios) if ratio > 0]
    if len(groups) < len(active):
        raise ValueError("Too few independent participant/trial groups for nonzero split ratios")
    rng = random.Random(seed)
    ordered = list(groups.values())
    rng.shuffle(ordered)
    ordered.sort(key=len, reverse=True)
    result = {s: [] for s in SPLITS}
    counts = {s: Counter() for s in SPLITS}
    targets = dict(zip(SPLITS, ratios))
    total = sum(totals.values())
    for index, group in enumerate(ordered):
        additions = Counter(stratum for _, stratum in group)
        empty = [s for s in active if not result[s]]
        candidates = empty if len(ordered) - index == len(empty) else active[:]
        rng.shuffle(candidates)

        def cost(split):
            # Change in squared deviation, normalized by each stratum's size.
            ratio = targets[split]
            score = sum(((counts[split][c] + n - ratio * totals[c]) ** 2
                         - (counts[split][c] - ratio * totals[c]) ** 2) / totals[c]
                        for c, n in additions.items())
            size = len(result[split])
            return score + ((size + len(group) - ratio * total) ** 2
                            - (size - ratio * total) ** 2) / total

        chosen = min(candidates, key=cost)
        result[chosen].extend(trial_id for trial_id, _ in group)
        counts[chosen].update(additions)
    return {s: sorted(ids) for s, ids in result.items()}


def resolve_splits(root, options=None, validation_splits=SPLITS):
    if (not validation_splits or len(set(validation_splits)) != len(validation_splits)
            or any(split not in SPLITS for split in validation_splits)):
        raise ValueError("validation_splits must contain distinct known split names")
    settings = split_settings(options)
    if settings["split_mode"] == "predefined":
        return read_splits(root, validation_splits)
    # Always split the full cohort, regardless of model, selected split or limit.
    return generate_splits(root, settings["split_ratios"], settings["split_seed"])
