"""Stage 9 contract tests and optional real, offline CPU LoRA tests."""

import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evaluation.labels import LABELS
from evaluation.metrics import classification_metrics
from evaluation.models import MODEL_IDS, load_lora_adapter, load_predictor, read_adapter_metadata
from evaluation.train import (SETTINGS, accumulation_groups, add_lora, answer_tokens,
                              completion_labels, environment_report, main, parser,
                              prepare_training_input, same_predictions, save_adapter,
                              selection_key, classification_improved, smoke_validation, trainable_report,
                              training_datasets, verify_gradients)


class TrainingContracts(unittest.TestCase):
    def test_approved_settings_and_explicit_action(self):
        self.assertEqual((SETTINGS["rank"], SETTINGS["alpha"], SETTINGS["dropout"]), (8, 16, 0.05))
        self.assertEqual((SETTINGS["frames"], SETTINGS["prompt"], SETTINGS["accumulation"]), (16, "minimal", 8))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser().parse_args([])
        args = parser().parse_args(["--smoke-test"])
        self.assertFalse(args.train)
        self.assertEqual(args.smoke_steps, 2)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--train", "--device", "cpu"])

    def test_environment_check_accepts_rocm_local_version_and_never_installs(self):
        versions = {"torch": "2.9.1+rocm6.4", "torchvision": "0.24.1+rocm6.4",
                    "transformers": "4.57.1", "peft": "0.17.1", "accelerate": "1.10.1"}
        with patch("evaluation.train.version", side_effect=versions.__getitem__):
            self.assertFalse(environment_report()["errors"])
        versions["transformers"] = "5.0.0"
        with patch("evaluation.train.version", side_effect=versions.__getitem__):
            self.assertIn("transformers", environment_report()["errors"][0])

    def test_answer_labels_mask_prompt_and_padding_and_shift_first_token(self):
        # A label-like ID in the question is not a supervision target.
        prefix, answer = [4, 91, 5], [91, 92, 99]
        labels = completion_labels(prefix, answer, padding=2)
        self.assertEqual(labels, [-100, -100, -100, 91, 92, 99, -100, -100])
        self.assertEqual([(i, token) for i, token in enumerate(labels[1:]) if token != -100],
                         [(2, 91), (3, 92), (4, 99)])
        for args in (([], answer), (prefix, []), (prefix, answer, -1)):
            with self.assertRaises(ValueError):
                completion_labels(*args)

    def test_answer_tokenization_all_direction_labels_and_terminator(self):
        # Character tokenizer deliberately makes every label multi-token.
        end = "<end>"
        tokenizer = SimpleNamespace(
            all_special_ids=[999],
            encode=lambda text, **_: [ord(c) for c in text.removesuffix(end)] + [999],
            decode=lambda ids, **_: "".join(end if i == 999 else chr(i) for i in ids))
        processor = SimpleNamespace(tokenizer=tokenizer, end_of_utterance_token=end)
        for task, labels in LABELS.items():
            for outcome, expected in enumerate(labels):
                answer, tokens = answer_tokens(processor, task, outcome)
                self.assertEqual(answer, expected)
                self.assertEqual(tokens[-1], 999)
                self.assertEqual(tokenizer.decode(tokens), " " + expected + end)
        tokenizer.decode = lambda *_, **__: "corrupted"
        with self.assertRaisesRegex(ValueError, "tokenization"):
            answer_tokens(processor, next(iter(LABELS)), 0)

    def test_partial_accumulation_preserves_all_199_recordings(self):
        groups = list(accumulation_groups(list(range(199))))
        self.assertEqual([len(g) for g in groups], [8]*24 + [7])
        self.assertEqual(sum(groups, []), list(range(199)))
        self.assertAlmostEqual(sum(1/len(groups[-1]) for _ in groups[-1]), 1.0)
        self.assertEqual(list(accumulation_groups([0])), [[0]])

    def test_selection_uses_direction_metrics_and_loss_only_for_ties(self):
        records = [{"task": task, "expected": "success", "predicted": "success"} for task in LABELS]
        metrics = classification_metrics(records)
        self.assertGreater(selection_key(metrics, 0.1), selection_key(metrics, 0.2))
        metrics["overall"]["macro_f1"] = 999
        self.assertEqual(selection_key(metrics, 0.1)[0], 0.25)
        with self.assertRaises(ValueError):
            selection_key(metrics, float("nan"))
        metrics["by_direction"].pop(next(iter(LABELS)))
        with self.assertRaises(ValueError):
            selection_key(metrics, 0.1)

    def test_improved_over_base_requires_classification_gain(self):
        metrics = classification_metrics([
            {"task": task, "expected": "success", "predicted": "success"} for task in LABELS])
        baseline = selection_key(metrics, 0.5)
        lower_loss = selection_key(metrics, 0.1)
        self.assertGreater(lower_loss, baseline)  # Keep checkpoint tie-breaking.
        self.assertFalse(classification_improved(lower_loss, baseline))
        self.assertFalse(classification_improved(baseline, baseline))
        self.assertFalse(classification_improved((baseline[0] - 0.1, 0), baseline))
        self.assertTrue(classification_improved((baseline[0] + 0.1, -10), baseline))

    def test_training_opens_only_train_and_val(self):
        tasks = list(LABELS)
        constructor = Mock(side_effect=lambda root, split, frames, **kwargs:
                           SimpleNamespace(trials=[{"task": t} for t in tasks]))
        class Dataset:
            trials = [{"task": t} for t in tasks]
            def __len__(self):
                return 2
        constructor.side_effect = lambda *args, **kwargs: Dataset()
        with patch.dict(sys.modules, {"evaluation.dataset": SimpleNamespace(HandoverDataset=constructor)}):
            train, val = training_datasets("synthetic")
        self.assertEqual([call.args[1] for call in constructor.call_args_list], ["train", "val"])
        for call in constructor.call_args_list:
            self.assertEqual(call.kwargs["validation_splits"], ("train", "val"))
            self.assertEqual(call.args[2], 16)
        self.assertIsNot(train, val)

    def test_smoke_validation_is_direction_only_and_does_not_mutate_dataset(self):
        tasks = list(LABELS)
        original = SimpleNamespace(trials=[{"task": tasks[0], "trial_id": "1"},
                                          {"task": tasks[0], "trial_id": "2"},
                                          {"task": tasks[1], "trial_id": "3"}])
        subset = smoke_validation(original)
        self.assertEqual([t["trial_id"] for t in subset.trials], ["1", "3"])
        self.assertEqual(len(original.trials), 3)

    def test_trainable_audit_rejects_extra_or_missing_parameters(self):
        target = "model.text_model.layers.0.self_attn.q_proj"
        names = {f"{target}.lora_{side}.default.weight": SimpleNamespace(requires_grad=True, numel=lambda: 32)
                 for side in ("A", "B")}
        names["model.vision_model.weight"] = SimpleNamespace(requires_grad=False, numel=lambda: 64)
        model = SimpleNamespace(named_parameters=lambda: names.items(), parameters=lambda: names.values())
        self.assertEqual(trainable_report(model, [target])["trainable_parameters"], 64)
        names["model.vision_model.weight"].requires_grad = True
        with self.assertRaisesRegex(ValueError, "extra"):
            trainable_report(model, [target])

    def test_adapter_metadata_revision_and_model_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            metadata = {"model_id": MODEL_IDS["smolvlm2"], "revision": "a"*40}
            (path / "training_metadata.json").write_text(json.dumps(metadata))
            (path / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": MODEL_IDS["smolvlm2"],
                                                                   "peft_type": "LORA"}))
            (path / "adapter_model.safetensors").write_bytes(b"fixture")
            self.assertEqual(read_adapter_metadata(path)["revision"], "a"*40)
            with self.assertRaisesRegex(ValueError, "base commit"):
                load_predictor("smolvlm2", revision="b"*40, adapter_path=path)
            with self.assertRaisesRegex(ValueError, "only for smolvlm2"):
                load_predictor("qwen3vl", adapter_path=path)
            metadata["revision"] = "main"
            (path / "training_metadata.json").write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "exact base commit"):
                read_adapter_metadata(path)

    def test_reload_comparison_checks_recordings_not_just_aggregate(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("a.csv", "b.csv")]
            def write(path, predictions, timing):
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=["trial_id", "task", "expected", "predicted",
                                                                 "raw_response", "correct", "total_seconds"])
                    writer.writeheader()
                    for i, prediction in enumerate(predictions):
                        writer.writerow(dict(trial_id=i, task="direction", expected="success", predicted=prediction,
                                             raw_response=prediction, correct=False, total_seconds=timing))
            write(paths[0], ["drop", "no_approach"], 1)
            write(paths[1], ["drop", "no_approach"], 2)
            self.assertTrue(same_predictions(*paths))
            write(paths[1], ["no_approach", "drop"], 2)
            self.assertFalse(same_predictions(*paths))

    def test_adapter_cli_serializes_path_and_excludes_test_during_validation(self):
        from evaluation.evaluate import main as evaluate
        samples = [{"trial_id": "01", "task": next(iter(LABELS)), "outcome": 0}]
        dataset = type("Dataset", (list,), {})(samples)
        dataset.trials = samples
        dataset.validation = {"participant_check": "incomplete"}
        constructor = Mock(return_value=dataset)
        predict = Mock(return_value={"raw_response": "success"})
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {
            "evaluation.dataset": SimpleNamespace(HandoverDataset=constructor),
            "transformers": SimpleNamespace(set_seed=Mock()),
        }), patch("evaluation.evaluate.load_predictor", return_value=(predict, {})) as load, \
             contextlib.redirect_stdout(io.StringIO()):
            output = Path(directory)/"evaluation"
            evaluate(["--model", "smolvlm2", "--adapter", directory, "--output", str(output)])
            self.assertEqual(constructor.call_args.kwargs["validation_splits"], ("train", "val"))
            self.assertEqual(load.call_args.kwargs["adapter_path"], Path(directory))
            self.assertEqual(json.loads((output/"config.json").read_text())["adapter"], directory)
            self.assertNotIn("outcome", predict.call_args.args[0])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            evaluate(["--model", "qwen3vl", "--adapter", "adapter"])


NATIVE = all(importlib.util.find_spec(name) is not None for name in
             ("torch", "torchvision", "transformers", "peft", "numpy", "PIL", "tokenizers", "num2words"))


@unittest.skipUnless(NATIVE, "Requires project + approved training dependencies; never downloads models")
class NativeTrainingTests(unittest.TestCase):
    def fixture(self):
        import torch
        from PIL import Image
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers
        from transformers import (PreTrainedTokenizerFast, SmolVLMConfig, SmolVLMForConditionalGeneration,
                                  SmolVLMProcessor, SmolVLMImageProcessor)
        from transformers.models.smolvlm.video_processing_smolvlm import SmolVLMVideoProcessor

        torch.manual_seed(42)
        special = ["[UNK]", "[PAD]", "<image>", "<fake_token_around_image>", "<global-img>",
                   "<end_of_utterance>", "<|im_start|>", "<video>"]
        vocab = {token: i for i, token in enumerate(special + sorted(pre_tokenizers.ByteLevel.alphabet()))}
        backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
                                           eos_token="<end_of_utterance>", additional_special_tokens=special[2:])
        tokenizer.model_input_names = ["input_ids", "attention_mask"]
        tokenizer.model_max_length = 4096
        processor = SmolVLMProcessor(
            image_processor=SmolVLMImageProcessor(), tokenizer=tokenizer, image_seq_len=4,
            video_processor=SmolVLMVideoProcessor(size={"longest_edge": 32}, max_image_size={"longest_edge": 32}))
        config = SmolVLMConfig(
            vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                           "num_attention_heads": 2, "image_size": 32, "patch_size": 8},
            text_config={"model_type": "llama", "vocab_size": len(tokenizer), "hidden_size": 16,
                         "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
                         "num_key_value_heads": 2, "max_position_embeddings": 4096,
                         "pad_token_id": tokenizer.pad_token_id, "eos_token_id": tokenizer.eos_token_id},
            image_token_id=processor.image_token_id, scale_factor=2, pad_token_id=tokenizer.pad_token_id)
        model = SmolVLMForConditionalGeneration(config)
        model.config._name_or_path = MODEL_IDS["smolvlm2"]
        model.name_or_path = MODEL_IDS["smolvlm2"]
        sample = {"trial_id": "000001", "task": list(LABELS)[1], "outcome": 2,
                  "frames": [Image.new("RGB", (32, 32), (10+i*10,)*3) for i in range(16)],
                  "frame_indices": [int(i*31/15) for i in range(16)], "fps": 20.0, "total_frames": 32,
                  "requested_frames": 16}
        return model, processor, sample

    def test_real_loss_mask_causal_shift_and_pixels(self):
        import torch
        from evaluation.models import prepare_smolvlm2
        from evaluation.prompts import classification_prompt
        model, processor, sample = self.fixture()
        inputs, audit = prepare_training_input(processor, sample, 4096)
        inference, _, _ = prepare_smolvlm2(processor, {k: v for k, v in sample.items() if k != "outcome"},
                                         classification_prompt(sample["task"], "minimal"))
        start = audit["answer_start"]
        self.assertEqual(inputs["input_ids"][0, :start].tolist(), inference["input_ids"][0].tolist())
        self.assertTrue((inputs["labels"][0, :start] == -100).all())
        self.assertEqual(audit["answer"], "no_release")
        self.assertEqual(audit["answer_ids"][-1], processor.tokenizer.eos_token_id)
        self.assertEqual(audit["video"]["frame_indices"], sample["frame_indices"])
        expected = torch.tensor([2*(10+i*10)/255-1 for i in range(16)])
        torch.testing.assert_close(inputs["pixel_values"][0].mean(dim=(1, 2, 3)), expected, atol=1e-5, rtol=1e-5)
        model.eval()
        output = model(**inputs, use_cache=False)
        logits = output.logits[0, start-1:-1].float()
        manual = torch.nn.functional.cross_entropy(logits, inputs["input_ids"][0, start:])
        torch.testing.assert_close(output.loss, manual)
        with self.assertRaisesRegex(ValueError, "context limit"):
            prepare_training_input(processor, sample, 2)

    def test_lora_backward_frozen_vision_and_save_reload(self):
        import torch
        model, processor, sample = self.fixture()
        base = {name: p.detach().clone() for name, p in model.named_parameters()}
        report = add_lora(model)
        self.assertEqual(report["trainable_parameters"], 2*2*8*(16+16))
        self.assertTrue(all("text_model.layers" in name for name in report["trainable_names"]))
        inputs, _ = prepare_training_input(processor, sample, 4096)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5)
        calls = []
        hook = model.model.vision_model.register_forward_hook(lambda *args: calls.append(True))
        model.train()
        model.model.vision_model.eval()
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            model(**inputs, use_cache=False).loss.backward()
            verify_gradients(model)
            optimizer.step()
        hook.remove()
        self.assertEqual(len(calls), 2)
        for name, p in model.named_parameters():
            if not p.requires_grad:
                original = name.replace(".base_layer", "")
                torch.testing.assert_close(p, base[original], atol=0, rtol=0)
        model.eval()
        with torch.no_grad():
            expected = model(**inputs, use_cache=False).logits
            changed_pixels = dict(inputs)
            changed_pixels["pixel_values"] = -inputs["pixel_values"]
            self.assertFalse(torch.equal(expected, model(**changed_pixels, use_cache=False).logits))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter"
            save_adapter(model, path, {"model_id": MODEL_IDS["smolvlm2"], "revision": "a"*40})
            with self.assertRaises(FileExistsError):
                save_adapter(model, path, {})
            restored, _, _ = self.fixture()
            restored.load_state_dict(base)
            load_lora_adapter(restored, path)
            self.assertFalse(any(p.requires_grad for p in restored.parameters()))
            restored.eval()
            with torch.no_grad():
                torch.testing.assert_close(restored(**inputs, use_cache=False).logits, expected, atol=0, rtol=0)
            # CPU-only precision check for the BF16-base GPU reload path: initial
            # adapter injection must not permanently round saved FP32 weights.
            low_precision, _, _ = self.fixture()
            low_precision.to(dtype=torch.bfloat16)
            load_lora_adapter(low_precision, path)
            originals = dict(model.named_parameters())
            for name, parameter in low_precision.named_parameters():
                if ".lora_" in name:
                    self.assertEqual(parameter.dtype, torch.float32)
                    torch.testing.assert_close(parameter, originals[name], atol=0, rtol=0)

    def test_partial_accumulation_matches_mean_gradient(self):
        import torch
        # Unequal per-example gradients make division by 8 instead of 3 observable.
        parameter = torch.nn.Parameter(torch.tensor(2.0))
        group = [1.0, 3.0, 7.0]
        for value in group:
            ((parameter-value).square()/len(group)).backward()
        actual = parameter.grad.clone()
        reference = torch.nn.Parameter(torch.tensor(2.0))
        torch.stack([(reference-value).square() for value in group]).mean().backward()
        torch.testing.assert_close(actual, reference.grad)

    def test_cpu_smoke_through_native_loader_and_existing_evaluator(self):
        import copy
        import torch
        from evaluation.train import run
        model, processor, sample = self.fixture()
        model.config._commit_hash = "a"*40
        base = copy.deepcopy(model.state_dict())
        config = copy.deepcopy(model.config)
        class Dataset:
            def __init__(self, split, count):
                self.split = split
                self.samples = [{**sample, "trial_id": f"{split}{i}", "task": list(LABELS)[i % 2], "outcome": i % 4}
                                for i in range(count)]
                self.trials = self.samples
                self.validation = {"splits": {"train": [f"train{i}" for i in range(9)],
                                               "val": ["val0", "val1"]}, "participant_check": "incomplete"}
            def __len__(self):
                return len(self.trials)
            def __getitem__(self, index):
                return self.trials[index]
        def fresh(*args, **kwargs):
            from transformers import SmolVLMForConditionalGeneration
            loaded = SmolVLMForConditionalGeneration(copy.deepcopy(config))
            loaded.load_state_dict(base)
            return loaded
        with tempfile.TemporaryDirectory() as directory, \
             patch("evaluation.train.environment_report", return_value={"errors": [], "packages": {}}), \
             patch("evaluation.train.training_datasets", return_value=(Dataset("train", 9), Dataset("val", 2))), \
             patch("transformers.AutoConfig.from_pretrained", side_effect=lambda *a, **k: copy.deepcopy(config)), \
             patch("transformers.AutoProcessor.from_pretrained", return_value=processor), \
             patch("transformers.AutoModelForImageTextToText.from_pretrained", side_effect=fresh):
            args = SimpleNamespace(device="cpu", dataset=Path(directory), output=Path(directory)/"run",
                                   smoke_test=True, smoke_steps=2, local_files_only=True, revision="a"*40)
            report = run(args)
            self.assertEqual(report["status"], "complete")
            self.assertTrue(report["reload_verified"])
            self.assertTrue(report["first_adapter_update_verified"])
            rows = [json.loads(line) for line in (args.output/"losses.jsonl").read_text().splitlines()]
            self.assertEqual([row["group_size"] for row in rows if "optimizer_step" in row], [8, 1])
            self.assertTrue(all(row["trial_id"].startswith("train") for row in rows if "trial_id" in row))
            self.assertTrue((args.output/"baseline"/"predictions.csv").is_file())
            self.assertTrue((args.output/"reloaded-validation"/"predictions.csv").is_file())
            self.assertIsNone(report["epochs"][0]["peak_gpu_allocated_bytes"])
            args.output = Path(directory)/"failed-run"
            with patch("evaluation.train._forward", side_effect=RuntimeError("synthetic failure")), \
                 self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                run(args)
            failure = json.loads((args.output/"config.json").read_text())
            self.assertEqual(failure["status"], "failed")
            self.assertIn("synthetic failure", failure["error"])
            self.assertTrue((args.output/"baseline"/"predictions.csv").is_file())

    def test_dataset_scope_never_reads_test_file_or_trial(self):
        from PIL import Image
        from evaluation.dataset import HandoverDataset
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "splits").mkdir()
            for split, ids in (("train", ["01", "02"]), ("val", ["03", "04"])):
                (root / "splits" / f"{split}.txt").write_text("\n".join(ids))
                for trial_id, task in zip(ids, LABELS):
                    trial = root / "trials" / trial_id
                    (trial / "events_visualization").mkdir(parents=True)
                    (trial / "label.json").write_text(json.dumps({"task": task, "outcome": 2}))
                    (trial / "video_info.txt").write_text("fps_used: 20.0\n")
                    for i in range(16):
                        Image.new("RGB", (8, 8), (i, 0, 0)).save(trial / "events_visualization" / f"frame_{i:06d}.jpg")
            # Intentionally malformed test split: a normal evaluation rejects it,
            # while training must never read it or require any test trial files.
            (root / "splits" / "test.txt").write_text("DO NOT READ")
            original = Path.read_text
            def guarded(path, *args, **kwargs):
                if path.name == "test.txt":
                    raise AssertionError("test split opened during training")
                return original(path, *args, **kwargs)
            with patch.object(Path, "read_text", guarded):
                train, val = training_datasets(root)
                self.assertEqual(train[0]["frame_indices"], list(range(16)))
                self.assertEqual(len(val), 2)
            with self.assertRaisesRegex(ValueError, "invalid trial ID"):
                HandoverDataset(root)


if __name__ == "__main__":
    unittest.main()
