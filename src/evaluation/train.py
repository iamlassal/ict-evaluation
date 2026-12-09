"""One approved SmolVLM2 LoRA experiment; no test-split access or auto-training.

Heavy imports are local so configuration, masking and selection tests need no GPU.
Run --check-environment, then --smoke-test; --train explicitly starts a full run.
"""

import argparse
from collections import Counter
from contextlib import nullcontext
import copy
import csv
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import random
import re
import time

from evaluation.evaluate import _write_json, positive_int, run_evaluation
from evaluation.labels import LABELS, outcome_label
from evaluation.models import GENERATION, MODEL_IDS, load_predictor, prepare_smolvlm2
from evaluation.prompts import classification_prompt

SETTINGS = {
    "model": "smolvlm2", "frames": 16, "prompt": "minimal", "mode": "zero-shot",
    "rank": 8, "alpha": 16, "dropout": 0.05, "bias": "none",
    "microbatch": 1, "accumulation": 8, "learning_rate": 5e-5,
    "weight_decay": 0.01, "max_grad_norm": 1.0, "warmup_steps": 5,
    "max_epochs": 3, "patience": 2, "seed": 42,
    "selection": "mean direction macro_f1; tie: lower mean recording validation loss",
    "loss": "mean answer-token CE per recording, then mean over recordings",
}
TARGET = re.compile(r"model\.text_model\.layers\.[0-9]+\.self_attn\.(q_proj|v_proj)")
PACKAGES = {"torch": "2.9.1", "torchvision": "0.24.1", "transformers": "4.57.1",
            "peft": "0.17.1", "accelerate": "1.10.1"}


def environment_report(check_runtime=False):
    """Read only. Never install packages or change the working ROCm environment."""
    installed, errors = {}, []
    for package, expected in PACKAGES.items():
        try:
            installed[package] = version(package)
        except PackageNotFoundError:
            installed[package] = None
        if installed[package] is None or installed[package].split("+")[0] != expected:
            errors.append(f"{package}: expected {expected}, found {installed[package]}")
    report = {"packages": installed, "errors": errors}
    if check_runtime and not errors:
        try:
            import torch
            import accelerate
            from peft import LoraConfig
            from transformers import SmolVLMForConditionalGeneration
            available = torch.cuda.is_available()
            report["runtime"] = {
                "rocm_version": torch.version.hip, "cuda_version": torch.version.cuda,
                "gpu_available": available,
                "gpu_name": torch.cuda.get_device_name() if available else None,
                "bf16_supported": torch.cuda.is_bf16_supported() if available else None,
                "gpu_arch": getattr(torch.cuda.get_device_properties(0), "gcnArchName", None) if available else None,
                "peft_import": LoraConfig.__name__, "model_import": SmolVLMForConditionalGeneration.__name__,
                "accelerate_import": accelerate.__version__,
            }
        except (ImportError, RuntimeError, OSError, AttributeError) as exc:
            errors.append(f"Runtime import/check failed: {exc}")
    return report


def answer_tokens(processor, task, outcome):
    """Tokenize a generation continuation, preserving the benchmark prefix IDs.

    Do not re-tokenize prefix+answer: a BPE merge across the assistant boundary
    could change the input on which the evaluator actually asks for an answer.
    """
    tokenizer = processor.tokenizer
    answer = outcome_label(task, outcome)
    end = processor.end_of_utterance_token
    end_ids = tokenizer.encode(end, add_special_tokens=False)
    if len(end_ids) != 1 or end_ids[0] not in tokenizer.all_special_ids:
        raise ValueError("Expected one native special end-of-answer token")
    ids = tokenizer.encode(" " + answer + end, add_special_tokens=False)
    decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if (decoded != " " + answer + end or len(ids) < 2 or ids[-1] != end_ids[0]
            or any(token in tokenizer.all_special_ids for token in ids[:-1])):
        raise ValueError(f"Answer tokenization did not preserve {answer!r} and its terminator")
    return answer, ids


def completion_labels(prefix, answer, padding=0):
    """Labels align with input IDs; the model performs the causal shift once."""
    if not prefix or not answer or type(padding) is not int or padding < 0:
        raise ValueError("A nonempty prefix/answer and nonnegative padding are required")
    labels = [-100] * len(prefix) + list(answer) + [-100] * padding
    # logits[prefix_length-1] must predict answer[0], including multi-token labels.
    shifted = [(i - 1, token) for i, token in enumerate(labels) if token != -100]
    if shifted != list(zip(range(len(prefix)-1, len(prefix)+len(answer)-1), answer)):
        raise ValueError("Invalid causal answer alignment")
    return labels


def prepare_training_input(processor, sample, context_limit):
    import torch

    prompt = classification_prompt(sample["task"], "minimal")
    visual = {key: value for key, value in sample.items() if key != "outcome"}
    inputs, rendered, video = prepare_smolvlm2(processor, visual, prompt)
    prefix = inputs["input_ids"][0].tolist()
    if inputs["attention_mask"][0].tolist() != [1] * len(prefix):
        raise ValueError("Microbatch 1 requires an unpadded prompt")
    answer, suffix = answer_tokens(processor, sample["task"], sample["outcome"])
    ids = prefix + suffix
    if len(ids) > context_limit:
        raise ValueError(f"Trial {sample['trial_id']}: training context limit exceeded; no truncation")
    labels = completion_labels(prefix, suffix)
    inputs["input_ids"] = torch.tensor([ids], dtype=torch.long)
    inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
    inputs["labels"] = torch.tensor([labels], dtype=torch.long)
    return inputs, {
        "trial_id": sample["trial_id"], "task": sample["task"], "outcome": sample["outcome"], "answer": answer,
        "prompt": prompt, "rendered_prompt": rendered, "video": video,
        "input_ids": ids, "labels": labels, "answer_ids": suffix,
        "answer_start": len(prefix), "first_answer_logit_index": len(prefix)-1,
    }


def accumulation_groups(order, size=8):
    if size < 1:
        raise ValueError("Accumulation size must be positive")
    for start in range(0, len(order), size):
        yield order[start:start + size]


def selection_key(metrics, loss):
    if not math.isfinite(loss):
        raise ValueError("Nonfinite validation loss")
    directions = metrics["by_direction"]
    if any(task not in directions or directions[task]["count"] == 0 for task in LABELS):
        raise ValueError("Checkpoint selection requires validation recordings in both directions")
    score = sum(directions[task]["macro_f1"] for task in LABELS) / len(LABELS)
    return score, -loss


def classification_improved(selected_key, baseline_key):
    """Loss breaks checkpoint ties, but is not classification improvement."""
    return selected_key[0] > baseline_key[0]


def add_lora(model):
    import torch
    from peft import LoraConfig

    targets = [name for name, module in model.named_modules()
               if TARGET.fullmatch(name) and isinstance(module, torch.nn.Linear)]
    layers = model.config.text_config.num_hidden_layers
    if len(targets) != 2 * layers:
        raise ValueError(f"Expected {2*layers} language q/v projections, found {len(targets)}")
    expected = sum(SETTINGS["rank"] * (model.get_submodule(name).in_features
                                     + model.get_submodule(name).out_features) for name in targets)
    model.requires_grad_(False)
    # Injection retains the native model class and the existing predictor closure.
    model.add_adapter(LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                                 target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    report = trainable_report(model, targets)
    if report["trainable_parameters"] != expected:
        raise ValueError("Unexpected LoRA parameter count")
    # Only the decoder checkpoints. Non-reentrant checkpointing needs no input
    # gradient hooks, which would unnecessarily retain the frozen vision graph.
    model.model.text_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    return report


def trainable_report(model, targets):
    allowed = {f"{name}.lora_{side}.default.weight" for name in targets for side in ("A", "B")}
    actual = {name for name, parameter in model.named_parameters() if parameter.requires_grad}
    if actual != allowed:
        raise ValueError(f"Unexpected trainable parameters: missing={allowed-actual}, extra={actual-allowed}")
    return {"target_modules": targets, "trainable_names": sorted(actual),
            "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "total_parameters": sum(p.numel() for p in model.parameters())}


def verify_gradients(model):
    import torch

    nonzero = False
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            if parameter.grad is not None:
                raise ValueError(f"Frozen parameter received a gradient: {name}")
        else:
            if parameter.grad is None or not torch.isfinite(parameter.grad).all().item():
                raise ValueError(f"Missing/nonfinite adapter gradient: {name}")
            nonzero |= bool(torch.count_nonzero(parameter.grad).item())
    # LoRA A can legitimately have zero gradient on the initial step (B=0).
    if not nonzero:
        raise ValueError("All adapter gradients are zero")


def save_adapter(model, path, metadata):
    from peft import get_peft_model_state_dict
    from safetensors.torch import save_file

    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    # Explicitly exclude embeddings: PEFT's auto policy can query the Hub to
    # compare vocab sizes, and no base parameter belongs in this experiment.
    state = get_peft_model_state_dict(model, save_embedding_layers=False)
    if not state or any(not name.endswith((".lora_A.weight", ".lora_B.weight")) for name in state):
        raise ValueError("Expected only LoRA A/B matrices in the adapter checkpoint")
    state = {"base_model.model." + name: tensor.detach().cpu().contiguous() for name, tensor in state.items()}
    save_file(state, str(path / "adapter_model.safetensors"), metadata={"format": "pt"})
    model.peft_config["default"].save_pretrained(path)
    _write_json(path / "training_metadata.json", metadata)


def training_datasets(root, split_options=None):
    from evaluation.dataset import HandoverDataset

    # Predefined mode never opens test.txt or test labels. Generated mode uses
    # all labels only to establish membership, never held-out frames for training.
    datasets = [HandoverDataset(root, split, 16, validation_splits=("train", "val"),
                                split_options=split_options)
                for split in ("train", "val")]
    if any(not len(dataset) for dataset in datasets):
        raise ValueError("Both train and val must be nonempty")
    if any({trial["task"] for trial in dataset.trials} != set(LABELS) for dataset in datasets):
        raise ValueError("Both train and val must contain both handover directions")
    return datasets


def smoke_validation(dataset):
    """One recording per direction, selected without consulting outcome labels."""
    subset = copy.copy(dataset)
    subset.trials = [next(t for t in dataset.trials if t["task"] == task) for task in LABELS]
    return subset


def same_predictions(first, second):
    """Ignore hardware timings but require the same per-recording responses."""
    fields = ("trial_id", "task", "expected", "predicted", "raw_response", "correct")
    def read(path):
        with Path(path).open(newline="") as stream:
            return [tuple(row[key] for key in fields) for row in csv.DictReader(stream)]
    return read(first) == read(second)


def _sync(device):
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def _memory(device, reset=False):
    if device != "cuda":
        return {"peak_gpu_allocated_bytes": None, "peak_gpu_reserved_bytes": None}
    import torch
    if reset:
        torch.cuda.reset_peak_memory_stats()
    return {"peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved()}


def _append(stream, record):
    stream.write(json.dumps(record, allow_nan=False) + "\n")
    stream.flush()


def _forward(model, inputs, device):
    import torch
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    inputs = inputs.to(device=device, dtype=dtype)
    with torch.autocast("cuda", dtype=torch.bfloat16) if device == "cuda" else nullcontext():
        loss = model(**inputs, use_cache=False).loss
    if not torch.isfinite(loss).item():
        raise ValueError("Nonfinite answer loss")
    return loss


def validation_loss(model, processor, dataset, device, context_limit):
    import torch
    model.eval()
    losses = []
    with torch.no_grad():
        for sample in dataset:
            inputs, _ = prepare_training_input(processor, sample, context_limit)
            losses.append(_forward(model, inputs, device).item())
    return sum(losses) / len(losses)


def run(args):
    from evaluation.splits import split_settings
    import torch
    from transformers import set_seed

    environment = environment_report(check_runtime=True)
    if environment["errors"]:
        raise RuntimeError("Environment check failed; no packages changed: " + "; ".join(environment["errors"]))
    if args.device == "cuda":
        if not torch.cuda.is_available() or not torch.version.hip or not torch.cuda.is_bf16_supported():
            raise RuntimeError("This experiment requires the working ROCm/BF16 GPU environment")
    set_seed(SETTINGS["seed"])
    split_options = split_settings(vars(args))
    train, val = training_datasets(args.dataset, split_options)
    if args.smoke_test:
        val = smoke_validation(val)
    predict, model_info = load_predictor("smolvlm2", args.device, args.local_files_only, args.revision)
    model, processor = predict.model, predict.processor
    revision = model_info["revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("An immutable checkpoint commit is required")
    context_limit = min(model.config.text_config.max_position_embeddings,
                        processor.tokenizer.model_max_length)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    config = {
        **SETTINGS, "dataset": str(args.dataset.resolve()), "model_info": model_info,
        **split_options, "configuration_file": getattr(args, "config", None),
        "configuration_toml": getattr(args, "configuration_toml", None),
        "environment": environment, "smoke_test": args.smoke_test,
        "smoke_steps": args.smoke_steps if args.smoke_test else None,
        "splits": train.validation["splits"], "participant_check": train.validation["participant_check"],
        "validation_trial_ids": [trial["trial_id"] for trial in val.trials],
        "training_counts": {task: dict(Counter(outcome_label(t["task"], t["outcome"])
                           for t in train.trials if t["task"] == task)) for task in LABELS},
        "prompts": {task: classification_prompt(task, "minimal") for task in LABELS},
        "status": "running", "epochs": [],
    }
    eval_config = {**SETTINGS, "split": "val", "generation": GENERATION,
                   "model_info": model_info, "trial_ids": [t["trial_id"] for t in val.trials]}
    metadata = {"model_id": MODEL_IDS["smolvlm2"], "revision": revision,
                "settings": SETTINGS, "smoke_test": args.smoke_test}
    _write_json(output / "config.json", config)
    _sync(args.device)
    started = time.perf_counter()
    try:
        # Full validation baseline, identical to adapter validation, including
        # generated predictions. Loading time is excluded from run duration.
        baseline = run_evaluation(val, predict, eval_config, output / "baseline")
        baseline_loss = validation_loss(model, processor, val, args.device, context_limit)
        config["baseline"] = {"metrics": baseline, "loss": baseline_loss}
        config["parameters"] = add_lora(model)
        _write_json(output / "config.json", config)
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=SETTINGS["learning_rate"],
                                     weight_decay=SETTINGS["weight_decay"], foreach=False)
        best, stale, step = None, 0, 0
        seen = set()
        with (output / "losses.jsonl").open("x") as log, (output / "inputs.jsonl").open("x") as audits:
            for epoch in range(1, (1 if args.smoke_test else SETTINGS["max_epochs"]) + 1):
                order = list(range(len(train)))
                random.Random(SETTINGS["seed"] + epoch).shuffle(order)
                if args.smoke_test:
                    # Exercise a partial group as well: default smoke = 8 + 1
                    # recordings, at most two optimizer updates, no repeated data.
                    order = order[:(args.smoke_steps-1)*SETTINGS["accumulation"] + 1]
                model.train()
                model.model.vision_model.eval()
                model.model.connector.eval()
                losses, epoch_peak = [], {"peak_gpu_allocated_bytes": None, "peak_gpu_reserved_bytes": None}
                _sync(args.device)
                epoch_started = time.perf_counter()
                for group in accumulation_groups(order, SETTINGS["accumulation"]):
                    optimizer.zero_grad(set_to_none=True)
                    _memory(args.device, reset=True)
                    _sync(args.device)
                    group_started = time.perf_counter()
                    lr = SETTINGS["learning_rate"] * min(1.0, (step + 1) / SETTINGS["warmup_steps"])
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr
                    for index in group:
                        sample = train[index]
                        inputs, audit = prepare_training_input(processor, sample, context_limit)
                        if sample["trial_id"] not in seen:
                            _append(audits, audit)
                            seen.add(sample["trial_id"])
                        # Observe the real frozen vision forward on the first
                        # backward pass, without enabling gradients in the tower.
                        vision_calls = []
                        hook = model.model.vision_model.register_forward_hook(
                            lambda *_: vision_calls.append(True)) if step == 0 else None
                        try:
                            loss = _forward(model, inputs, args.device)
                            value = loss.item()
                            (loss / len(group)).backward()
                            if hook is not None and not vision_calls:
                                raise ValueError("Frozen vision encoder was not executed")
                        finally:
                            if hook is not None:
                                hook.remove()
                        losses.append(value)
                        _append(log, {"epoch": epoch, "step": step+1, "trial_id": sample["trial_id"],
                                      "loss": value, "answer": audit["answer"], "group_size": len(group)})
                    verify_gradients(model)
                    grad_norm = torch.nn.utils.clip_grad_norm_(parameters, SETTINGS["max_grad_norm"],
                                                              error_if_nonfinite=True)
                    before_step = [p.detach().cpu().clone() for p in parameters] if step == 0 else None
                    optimizer.step()
                    if before_step is not None:
                        if all(torch.equal(old, p.detach().cpu()) for old, p in zip(before_step, parameters)):
                            raise ValueError("Optimizer did not change any adapter parameters")
                        config["first_backward_verified"] = True
                        config["frozen_vision_forward_verified"] = True
                        config["first_adapter_update_verified"] = True
                        _write_json(output / "config.json", config)
                    step += 1
                    _sync(args.device)
                    memory = _memory(args.device)
                    for key, value in memory.items():
                        if value is not None:
                            epoch_peak[key] = max(epoch_peak[key] or 0, value)
                    _append(log, {"epoch": epoch, "optimizer_step": step, "learning_rate": lr,
                                  "gradient_norm": float(grad_norm), "group_size": len(group),
                                  "seconds": time.perf_counter()-group_started, **memory})
                    if args.smoke_test and step >= args.smoke_steps:
                        break
                optimizer.zero_grad(set_to_none=True)
                _sync(args.device)
                training_seconds = time.perf_counter() - epoch_started
                model.eval()
                adapter = output / f"epoch-{epoch}" / "adapter"
                save_adapter(model, adapter, {**metadata, "epoch": epoch, "optimizer_step": step})
                val_loss = validation_loss(model, processor, val, args.device, context_limit)
                metrics = run_evaluation(val, predict, {**eval_config, "adapter": str(adapter), "epoch": epoch},
                                         adapter.parent / "validation")
                key = selection_key(metrics, val_loss)
                improved = best is None or key > best
                if improved:
                    best, stale = key, 0
                    _write_json(output / "best.json", {"adapter": str(adapter.resolve()), "epoch": epoch,
                                                       "selection_score": key[0], "validation_loss": val_loss})
                else:
                    stale += 1
                config["epochs"].append({"epoch": epoch, "optimizer_steps": step, "train_loss": sum(losses)/len(losses),
                                         "validation_loss": val_loss, "metrics": metrics, "selected": improved,
                                         "training_seconds": training_seconds, **epoch_peak})
                _write_json(output / "config.json", config)
                if stale >= SETTINGS["patience"]:
                    break
        # A fresh base+adapter load proves serialization and evaluator inference.
        # Release the training model first to avoid holding two base checkpoints.
        best_path = Path(json.loads((output / "best.json").read_text())["adapter"])
        reference = json.loads((best_path.parent / "validation" / "metrics.json").read_text())
        del optimizer, parameters, model, processor, predict, inputs, loss
        if args.device == "cuda":
            torch.cuda.empty_cache()
        reloaded, reload_info = load_predictor("smolvlm2", args.device, args.local_files_only,
                                               adapter_path=best_path)
        reloaded_metrics = run_evaluation(val, reloaded, {**eval_config, "model_info": reload_info},
                                          output / "reloaded-validation")
        # Timing/memory can differ, classification must survive adapter reload.
        if any(reloaded_metrics[key] != reference[key] for key in ("overall", "by_direction")):
            raise ValueError("Reloaded adapter classification metrics differ from the saved checkpoint")
        if not same_predictions(best_path.parent / "validation" / "predictions.csv",
                                output / "reloaded-validation" / "predictions.csv"):
            raise ValueError("Reloaded adapter changed per-recording predictions")
        config["reload_verified"] = True
        config["comparison"] = {"baseline_selection_score": selection_key(baseline, baseline_loss)[0],
                                "adapter_selection_score": best[0],
                                "improved_over_base": classification_improved(best, selection_key(baseline, baseline_loss))}
        config["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        config["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        config["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        _sync(args.device)
        config["duration_seconds"] = time.perf_counter() - started
        _write_json(output / "config.json", config)
    return config


def parser():
    from evaluation.config import add_config_arguments
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_config_arguments(cli)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-environment", action="store_true", help="report package compatibility without loading data")
    action.add_argument("--smoke-test", action="store_true", help="bounded training, validation and adapter reload")
    action.add_argument("--train", action="store_true", help="explicitly launch the approved experiment (up to 3 epochs)")
    cli.add_argument("--dataset", type=Path, default=Path("dataset"))
    cli.add_argument("--output", type=Path, help="new run directory; existing results are never overwritten")
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="CPU permitted for explicit smoke tests only")
    cli.add_argument("--smoke-steps", type=positive_int, default=2, help="maximum optimizer updates in a smoke test")
    cli.add_argument("--revision", default="main")
    cli.add_argument("--local-files-only", action="store_true")
    return cli


def main(argv=None):
    from evaluation.config import parse_config_args
    cli = parser()
    args = parse_config_args(cli, argv)
    if args.check_environment:
        report = environment_report(check_runtime=True)
        print(json.dumps(report, indent=2))
        return 1 if report["errors"] else 0
    if args.train and args.device == "cpu":
        cli.error("Full training requires the approved ROCm GPU; use --smoke-test for CPU verification")
    args.output = args.output or Path("results") / (
        "smolvlm2_lora_" + ("smoke_" if args.smoke_test else "") + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    if args.output.exists():
        cli.error(f"Output already exists: {args.output}")
    report = environment_report()
    if report["errors"]:
        cli.error("Environment incompatible; no packages changed: " + "; ".join(report["errors"]))
    result = run(args)
    print(f"Saved {result['status']} run to {args.output}; selected adapter: {args.output / 'best.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
