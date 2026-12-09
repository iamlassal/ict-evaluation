"""Read-only dataset validation, uniform sampling, and PIL frame loading."""

import math
import re
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from evaluation.splits import SPLITS, read_label, read_splits, resolve_splits


def uniform_indices(total_frames, num_frames=16):
    """Floor a NumPy linspace; 'all' retains every original frame index."""
    if type(total_frames) is not int or total_frames < 1:
        raise ValueError("total_frames must be a positive integer")
    if num_frames == "all":
        return np.arange(total_frames, dtype=np.int64).tolist()
    if type(num_frames) is not int or num_frames < 1:
        raise ValueError("num_frames must be a positive integer or 'all'")
    if total_frames < num_frames:
        raise ValueError(f"Insufficient frames: requested {num_frames}, found {total_frames}")
    return np.linspace(0, total_frames - 1, num=num_frames, dtype=np.int64).tolist()


def read_trial(root, trial_id, num_frames=16):
    path = Path(root) / "trials" / trial_id
    if not path.is_dir():
        raise ValueError(f"Missing trial directory: {path}")
    try:
        label = read_label(root, trial_id)
        metadata = {}
        for line in (path / "video_info.txt").read_text().splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                if key.strip() in metadata:
                    raise ValueError(f"Duplicate video metadata key: {key.strip()}")
                metadata[key.strip()] = value.strip()
        fps = float(metadata["fps_used"])
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("fps_used must be finite and positive")
        if "frame_interval_us" in metadata:
            interval = float(metadata["frame_interval_us"])
            if not math.isfinite(interval) or not math.isclose(fps * interval, 1e6, rel_tol=1e-4):
                raise ValueError("frame_interval_us is inconsistent with fps_used")
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Trial {trial_id}: invalid or unreadable metadata: {exc}") from exc

    indexed_paths = []
    for frame in (path / "events_visualization").glob("frame_*.jpg"):
        match = re.fullmatch(r"frame_([0-9]+)\.jpg", frame.name)
        if match is None:
            raise ValueError(f"Trial {trial_id}: invalid frame filename: {frame.name}")
        indexed_paths.append((int(match[1]), frame))
    indexed_paths.sort()
    if not indexed_paths:
        raise ValueError(f"Trial {trial_id}: no event JPEG frames in events_visualization")
    indices = [index for index, _ in indexed_paths]
    if indices != list(range(len(indices))):
        raise ValueError(f"Trial {trial_id}: frame indices must be contiguous from 0 (missing/duplicate frames)")
    try:
        uniform_indices(len(indices), num_frames)
        for _, frame in indexed_paths:
            with Image.open(frame) as image:
                image.verify()
    except (OSError, ValueError, SyntaxError) as exc:
        raise ValueError(f"Trial {trial_id}: invalid event frames: {exc}") from exc

    participant = label.get("participant_id")
    return {
        "trial_id": trial_id,
        "task": label["task"],
        "outcome": label["outcome"],
        "fps": fps,
        "frame_paths": [frame for _, frame in indexed_paths],
        "participant_id": None if participant is None else str(participant),
    }


def validate_dataset(root, num_frames=16, split_frame_counts=None, validation_splits=SPLITS, *, split_options=None):
    """Validate every referenced trial before evaluation; never repair data."""
    # Validate the configuration even when the split files are empty.
    if num_frames != "all" and (type(num_frames) is not int or num_frames < 1):
        raise ValueError("num_frames must be a positive integer or 'all'")
    root = Path(root)
    splits = resolve_splits(root, split_options, validation_splits)
    if not (root / "trials").is_dir():
        raise ValueError(f"Missing trials directory: {root / 'trials'}")
    trials = {}
    participants = {}
    missing_participants = []
    for split in validation_splits:
        ids = splits[split]
        for trial_id in ids:
            required_frames = (split_frame_counts or {}).get(split, num_frames)
            trial = read_trial(root, trial_id, required_frames)
            trials[trial_id] = trial
            participant = trial["participant_id"]
            if participant is None:
                missing_participants.append(trial_id)
            elif participant in participants and participants[participant] != split:
                raise ValueError(f"Participant overlap: {participant!r} in {participants[participant]} and {split}")
            else:
                participants[participant] = split
    directories = {p.name for p in (root / "trials").iterdir() if p.is_dir()}
    return {
        "splits": splits,
        "trials": trials,
        "unreferenced_trials": sorted(directories - trials.keys()),
        "participant_check": "incomplete" if missing_participants or not trials else "complete",
        "missing_participant_ids": missing_participants,
    }


class HandoverDataset(Dataset):
    """Validated trial metadata plus on-demand, model-independent PIL images."""

    def __init__(self, root="dataset", split="val", num_frames=16, split_frame_counts=None,
                 *, validation_splits=SPLITS, split_options=None):
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; choose from {SPLITS}")
        if split not in validation_splits:
            raise ValueError("The selected split must be included in validation_splits")
        self.split = split
        self.num_frames = num_frames
        self.validation = validate_dataset(root, num_frames, split_frame_counts, validation_splits,
                                           split_options=split_options)
        self.trials = [self.validation["trials"][trial_id] for trial_id in self.validation["splits"][split]]
        if split_frame_counts is not None:
            for trial in self.trials:
                uniform_indices(len(trial["frame_paths"]), num_frames)

    def __len__(self):
        return len(self.trials)

    def __getitem__(self, index):
        trial = self.trials[index]
        paths = trial["frame_paths"]
        indices = uniform_indices(len(paths), self.num_frames)
        frames = []
        for frame_index in indices:
            try:
                with Image.open(paths[frame_index]) as image:
                    frames.append(image.convert("RGB"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"Trial {trial['trial_id']}: cannot load {paths[frame_index]}: {exc}") from exc
        return {
            "trial_id": trial["trial_id"],
            "task": trial["task"],
            "outcome": trial["outcome"],
            "frames": frames,
            "frame_indices": indices,
            "fps": trial["fps"],
            "total_frames": len(paths),
            "requested_frames": self.num_frames,
            "timestamps": [i / trial["fps"] for i in indices],
        }
