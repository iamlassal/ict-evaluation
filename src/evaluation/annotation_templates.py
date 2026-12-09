"""Create editable, unannotated sidecars; never read labels or predictions."""

import argparse
import csv
import json
import math
from pathlib import Path
import re
import tomllib


# Illustrative Stage 12 event names, pending researcher-approved definitions.
EVENTS = (
    "human_approach", "object_presented", "receiver_grasp",
    "giver_release", "object_drop", "transfer_completed",
)


def generate_templates(config_path):
    """Read only split lists, video metadata, and original frame filenames."""
    with Path(config_path).open("rb") as stream:
        config = tomllib.load(stream)
    root = Path(config["dataset"]).resolve()
    output = Path(config["output"]).resolve()
    if output == root or root in output.parents:
        raise ValueError("Annotation output must be outside the dataset")
    split = config["split"]
    if split not in ("train", "val", "test"):
        raise ValueError("split must be train, val, or test")
    trial_ids = config["trial_ids"]
    if (not isinstance(trial_ids, list) or not trial_ids
            or any(not isinstance(t, str) or not re.fullmatch(r"[0-9]+", t)
                   for t in trial_ids)
            or len(set(trial_ids)) != len(trial_ids)):
        raise ValueError("trial_ids must be a nonempty list of distinct digit strings")
    splits = {
        name: set((root / "splits" / f"{name}.txt").read_text().split())
        for name in ("train", "val", "test")
    }
    prepared = []
    for trial_id in trial_ids:
        if [name for name, ids in splits.items() if trial_id in ids] != [split]:
            raise ValueError(f"Trial {trial_id} must belong only to split {split}")
        target = output / f"{trial_id}.json"
        reference = output / f"{trial_id}.frames.csv"
        if target.exists() or reference.exists() or target.is_symlink() or reference.is_symlink():
            raise FileExistsError(f"Refusing to overwrite annotations/reference for {trial_id}")
        trial = root / "trials" / trial_id
        metadata = dict(
            (key.strip(), value.strip())
            for line in (trial / "video_info.txt").read_text().splitlines()
            if ":" in line
            for key, value in [line.split(":", 1)]
        )
        fps = float(metadata["fps_used"])
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Trial {trial_id}: fps_used must be finite and positive")
        frames = []
        for path in (trial / "events_visualization").glob("frame_*.jpg"):
            match = re.fullmatch(r"frame_([0-9]+)\.jpg", path.name)
            if match is None:
                raise ValueError(f"Invalid frame filename: {path}")
            frames.append((int(match[1]), path.name))
        frames.sort()
        if not frames or len({index for index, _ in frames}) != len(frames):
            raise ValueError(f"Trial {trial_id}: missing or duplicate frame indices")
        annotation = {
            "schema_version": 1,
            "trial_id": trial_id,
            "split": split,
            "source": {
                "frame_directory": str(trial / "events_visualization"),
                "video_info": metadata,
                "frame_reference": reference.name,
                "timestamp_basis": "source_frame_index / fps_used",
            },
            "provenance": {
                "annotator": None, "annotated_at": None, "definitions_version": None,
            },
            "events": {
                event: {"status": "unknown", "frame": None,
                        "timestamp_seconds": None, "notes": ""}
                for event in EVENTS
            },
            "failure_cause": None,
            "notes": "Unreviewed template; no ground truth supplied.",
        }
        prepared.append((target, reference, annotation, frames, fps))

    output.mkdir(parents=True, exist_ok=True)
    for target, reference, annotation, frames, fps in prepared:
        with target.open("x") as stream:
            stream.write(json.dumps(annotation, indent=2) + "\n")
        with reference.open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("frame", "filename", "timestamp_seconds"))
            writer.writerows((index, name, index / fps) for index, name in frames)
    return [target for target, *_ in prepared]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="Commented TOML configuration")
    args = parser.parse_args()
    for path in generate_templates(args.config):
        print(path)


if __name__ == "__main__":
    main()
