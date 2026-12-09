"""Stage 11: one TOML-configured classification experiment per invocation."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
import tomllib

from evaluation.evaluate import run_evaluation
from evaluation.labels import LABELS
from evaluation.models import MODEL_IDS, load_predictor
from evaluation.prompts import classification_prompt, normalize_response
from evaluation.splits import SPLIT_OPTIONS, split_settings


def reasoning_prompt(task, strategy="reasoning"):
    if strategy != "reasoning":
        return classification_prompt(task, strategy)
    interaction, labels, _ = classification_prompt(task).split("\n")
    return (
        f"{interaction}\n{labels}\n"
        "These are event-camera frames; stationary objects may be hard to observe. "
        "Describe two or three relevant visual observations in chronological order, "
        "then give a short explanation supported by those observations. "
        "Consider approach, grasp, release, transfer, and any object drop. "
        "State when an observation is uncertain; do not assume unobserved events occurred. "
        "Keep the response brief.\n"
        "Finish with exactly one line in this format: OUTCOME: <label>\n"
        "Replace <label> with one valid label above. Write nothing after that line."
    )


def parse_outcome(response, task):
    """Require one explicit outcome line at the end; never mine prose for labels."""
    labels = LABELS[task]
    lines = response.strip().splitlines()
    if not lines or sum(bool(re.search(r"\bOUTCOME\s*:", line, re.IGNORECASE)) for line in lines) != 1:
        return "invalid"
    match = re.fullmatch(r"\s*OUTCOME:\s*([a-z_]+)\s*", lines[-1], re.IGNORECASE)
    label = match[1].lower() if match else "invalid"
    return label if label in labels else "invalid"


def read_config(path):
    text = Path(path).read_text()
    config = tomllib.loads(text)
    required = {"model", "split", "prompt", "adapter", "frames", "device", "max_new_tokens",
                "seed", "limit", "dataset", "output", "revision", "local_files_only"}
    if required - set(config) or set(config) - required - SPLIT_OPTIONS:
        raise ValueError(f"Missing options: {required - set(config)}; unknown options: {set(config) - required - SPLIT_OPTIONS}")
    config.update(split_settings(config))
    for key, choices in (("model", MODEL_IDS), ("split", ("train", "val", "test")),
                         ("prompt", ("reasoning", "minimal", "observation-guided")),
                         ("device", ("auto", "cpu", "cuda"))):
        if config[key] not in choices:
            raise ValueError(f"{key} must be one of {tuple(choices)}")
    for key, minimum in (("max_new_tokens", 1), ("seed", 0), ("limit", 0)):
        if type(config[key]) is not int or config[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    if config["seed"] >= 2**32:
        raise ValueError("seed must be < 4294967296")
    frames = config["frames"]
    if frames != "all" and (type(frames) is not int or frames < (2 if config["model"] == "qwen3vl" else 1)):
        raise ValueError("frames must be positive (>= 2 for Qwen) or 'all'")
    if config["adapter"] and config["model"] != "smolvlm2":
        raise ValueError("Only SmolVLM2 supports the existing adapter")
    if type(config["local_files_only"]) is not bool:
        raise ValueError("local_files_only must be true or false")
    return config, text


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", nargs="?", type=Path, default=Path("reasoning.toml"))
    args = cli.parse_args(argv)
    config, source = read_config(args.config)
    from evaluation.dataset import HandoverDataset
    from transformers import set_seed

    # Development does not need the held-out test split, including for adapters.
    splits = ("train", "val", "test") if config["split"] == "test" else ("train", "val")
    dataset = HandoverDataset(config["dataset"], config["split"], config["frames"],
                              validation_splits=splits, split_options=config)
    limit = config["limit"] or None
    if not len(dataset):
        raise ValueError("The selected split is empty")
    set_seed(config["seed"])
    predict, info = load_predictor(
        config["model"], config["device"], config["local_files_only"], config["revision"],
        adapter_path=config["adapter"] or None, max_new_tokens=config["max_new_tokens"],
    )
    output = Path(config["output"]) / (
        f"{config['model']}_{config['prompt']}_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    saved = {
        **config, "dataset": str(Path(config["dataset"]).resolve()), "output": str(output.resolve()),
        "adapter": str(Path(config["adapter"]).resolve()) if config["adapter"] else None,
        "experiment": "classification", "mode": "zero-shot", "input_order": "chronological",
        "configuration_file": str(args.config.resolve()), "configuration_toml": source,
        "model_info": info, "generation": info["generation"],
        "trial_ids": [trial["trial_id"] for trial in dataset.trials[:limit]],
        "participant_check": dataset.validation["participant_check"],
        "splits": dataset.validation["splits"],
    }
    metrics = run_evaluation(
        dataset, predict, saved, output, limit,
        prompt_builder=reasoning_prompt,
        response_parser=parse_outcome if config["prompt"] == "reasoning" else normalize_response,
    )
    print(f"Saved {metrics['overall']['count']} predictions to {output}")
    print(f"Accuracy: {metrics['overall']['accuracy']:.3f}; invalid: {metrics['overall']['invalid_count']}")


if __name__ == "__main__":
    main()
