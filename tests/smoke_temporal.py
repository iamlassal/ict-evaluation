"""Small real SmolVLM2 execution check on synthetic fixtures, NOT an accuracy study.

PYTHONPATH=src:tests python tests/smoke_temporal.py /absolute/new/output/directory
Uses existing cached weights/environment; writes fixtures and four matched runs.
Optionally append condition names to run only those conditions after a fix.
"""

import json
from pathlib import Path
import shutil
import sys

from transformers import set_seed

from evaluation.dataset import read_trial
from evaluation.models import load_predictor
from evaluation.vqa import read_config, run_vqa, validate_annotation
from test_temporal import TemporalTests


def main():
    output = Path(sys.argv[1]).resolve()
    output.mkdir(parents=True, exist_ok=False)
    fixture = TemporalTests()
    fixture.setUp()
    try:
        shutil.copytree(fixture.dataset, output / "fixture_dataset")
        shutil.copytree(fixture.annotations, output / "fixture_annotations")
        base = {**fixture.config, "dataset": str(output / "fixture_dataset"),
                "annotations": str(output / "fixture_annotations"), "trial_ids": ["000001"],
                "output": str(output), "max_new_tokens": 16}
        set_seed(base["seed"])
        predict, info = load_predictor(base["model"], base["device"], True, base["revision"],
                                       max_new_tokens=base["max_new_tokens"])
        for order in sys.argv[2:] or ("chronological", "shuffled", "reversed", "text-only"):
            values = {**base, "input_order": order}
            source = "# SYNTHETIC SOFTWARE SMOKE ONLY. Labels/policy have no scientific meaning.\n"
            source += "\n".join(f"{key} = {json.dumps(value)}" for key, value in values.items()) + "\n"
            path = output / f"{order}.toml"
            path.write_text(source)
            config, _ = read_config(path)
            trial = read_trial(config["dataset"], "000001", config["frames"])
            annotation = json.loads((Path(config["annotations"]) / "000001.json").read_text())
            validate_annotation(annotation, trial, config)
            set_seed(config["seed"])
            run_vqa([(trial, annotation)], predict,
                    {**config, "configuration_toml": source, "model_info": info,
                     "experiment": "temporal_controls", "synthetic_smoke_only": True}, output / order)
            print(f"Completed synthetic real-model smoke: {order}", flush=True)
    finally:
        fixture.doCleanups()


if __name__ == "__main__":
    main()
