"""CPU-only selection, conversation, evaluation, and multi-video contracts."""

import copy
import csv
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evaluation.demonstrations import demonstration_manifest, select_demonstrations
from evaluation.evaluate import main, run_evaluation
from evaluation.labels import LABELS, outcome_label
from evaluation.metrics import classification_metrics
from evaluation.prompts import PROMPT_STRATEGIES, classification_prompt, few_shot_conversation

R2H, H2R = LABELS


def sample(trial_id, task=R2H, outcome=0, count=2, fps=20.0):
    indices = list(range(0, 3*count, 3))
    return {"trial_id": trial_id, "task": task, "outcome": outcome,
            "frames": [f"{trial_id}/frame_{i}" for i in indices], "frame_indices": indices,
            "fps": fps, "total_frames": 30, "timestamps": [i/fps for i in indices]}


class FixtureDataset:
    def __init__(self, samples, split="train"):
        self.samples = samples
        self.trials = [{key: row[key] for key in ("trial_id", "task", "outcome")} for row in samples]
        self.split = split
        self.loaded = []
        self.validation = {"splits": {"train": [row["trial_id"] for row in samples], "val": ["900001"], "test": ["900002"]},
                           "participant_check": "incomplete"}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        self.loaded.append(index)
        return copy.deepcopy(self.samples[index])


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.training = FixtureDataset([sample(f"{i:06d}", task, outcome)
                                       for i, (task, outcome) in enumerate((task, outcome) for task in LABELS for outcome in range(4) for _ in range(3))])
        self.targets = [{"trial_id": "900001", "task": R2H}]

    def test_deterministic_and_independent_of_input_order(self):
        first = select_demonstrations(self.training, self.targets, 4, seed=7)
        second = select_demonstrations(FixtureDataset(list(reversed(self.training.samples))), self.targets, 4, seed=7)
        self.assertEqual(first, second)
        other_seed = select_demonstrations(self.training, self.targets, 4, seed=8)
        self.assertNotEqual(first, other_seed)

    def test_distinct_classes_before_repeating_and_direction_match(self):
        targets = self.targets + [{"trial_id": "900002", "task": H2R}]
        result = select_demonstrations(self.training, targets, 7)
        for task, examples in result.items():
            self.assertEqual(len(examples), 7)
            self.assertEqual({row["outcome"] for row in examples[:4]}, {0, 1, 2, 3})
            self.assertEqual(len({row["trial_id"] for row in examples}), 7)
            self.assertTrue(all(row["task"] == task and row["split"] == "train" for row in examples))

    def test_missing_classes_still_cover_available_classes(self):
        training = FixtureDataset([row for row in self.training.samples if row["outcome"] in (0, 3)])
        selected = select_demonstrations(training, self.targets, 3)[R2H]
        self.assertEqual({row["outcome"] for row in selected[:2]}, {0, 3})

    def test_other_targets_and_target_labels_do_not_change_selection(self):
        expected = select_demonstrations(self.training, self.targets, 2)
        targets = [{**self.targets[0], "outcome": 3}, {"trial_id": "900002", "task": H2R, "outcome": 2}]
        self.assertEqual(select_demonstrations(self.training, targets, 2)[R2H], expected[R2H])

    def test_all_targets_excluded_and_only_selected_frames_loaded(self):
        targets = [{"trial_id": f"{i:06d}", "task": R2H} for i in range(3)]
        result = select_demonstrations(self.training, targets, 4)[R2H]
        self.assertTrue({row["trial_id"] for row in result}.isdisjoint({row["trial_id"] for row in targets}))
        self.assertEqual(len(self.training.loaded), 4)
        self.assertTrue(all(row["frames"] for row in result))

    def test_rejects_validation_test_and_forged_provenance(self):
        for split in ("val", "test"):
            self.training.split = split
            with self.assertRaisesRegex(ValueError, "train split"):
                select_demonstrations(self.training, self.targets, 1)
        self.training.split = "train"
        self.training.validation["splits"]["val"].append("000000")
        with self.assertRaisesRegex(ValueError, "provenance"):
            select_demonstrations(self.training, self.targets, 1)

    def test_insufficient_examples(self):
        with self.assertRaisesRegex(ValueError, "requested 13, available 12"):
            select_demonstrations(self.training, self.targets, 13)
        self.assertEqual(self.training.loaded, [])
        with self.assertRaisesRegex(ValueError, "positive integer"):
            select_demonstrations(self.training, self.targets, 0)

    def test_missing_test_split_preserves_loaded_holdout_and_train_provenance(self):
        expected = select_demonstrations(self.training, self.targets, 2)
        del self.training.validation["splits"]["test"]
        self.assertEqual(select_demonstrations(self.training, self.targets, 2), expected)
        self.training.validation["splits"]["val"].append("000000")
        with self.assertRaisesRegex(ValueError, "provenance"):
            select_demonstrations(self.training, self.targets, 2)
        self.training.validation["splits"]["val"].remove("000000")
        self.training.validation["splits"]["train"].remove("000000")
        with self.assertRaisesRegex(ValueError, "provenance"):
            select_demonstrations(self.training, self.targets, 2)

    def test_manifest_preserves_labels_order_and_timing(self):
        selected = select_demonstrations(self.training, self.targets, 3)
        manifest = demonstration_manifest(selected, self.targets, 3, 2)
        for source, saved in zip(selected[R2H], manifest[R2H]):
            self.assertEqual(saved["trial_id"], source["trial_id"])
            self.assertEqual(saved["label"], outcome_label(R2H, source["outcome"]))
            self.assertEqual(saved["frame_indices"], source["frame_indices"])
            self.assertEqual(saved["timestamps"], source["timestamps"])
        self.assertEqual(json.loads(json.dumps(manifest)), manifest)


class ConversationTests(unittest.TestCase):
    def test_all_strategies_and_directions_have_labeled_video_turns(self):
        for task in LABELS:
            for strategy in PROMPT_STRATEGIES:
                target = sample("900001", task, 3)
                examples = [{**sample("000001", task, 2), "split": "train"}, {**sample("000002", task, 0), "split": "train"}]
                prompt = classification_prompt(task, strategy)
                messages = few_shot_conversation(target, prompt, examples)
                self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "assistant", "user"])
                self.assertEqual([messages[i]["content"][0]["text"] for i in (1, 3)], [outcome_label(task, 2), "success"])
                for i in (0, 2, 4):
                    self.assertEqual(messages[i]["content"], [{"type": "video"}, {"type": "text", "text": prompt}])
                self.assertEqual(few_shot_conversation({**target, "outcome": 0}, prompt, examples), messages)

    def test_rejects_text_only_wrong_direction_target_and_nontraining(self):
        target = sample("900001")
        example = {**sample("000001"), "split": "train"}
        for change in ({"frames": []}, {"task": H2R}, {"split": "val"}, {"trial_id": "900001"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                few_shot_conversation(target, "question", [{**example, **change}])
        with self.assertRaises(ValueError):
            few_shot_conversation(target, "question", [example, example])


class FewShotEvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name) / "run"
        self.training = FixtureDataset([sample(f"{i:06d}", outcome=i % 4) for i in range(8)])
        self.dataset = FixtureDataset([sample("900001", outcome=3, count=4), sample("900002", outcome=0, count=4)], "val")
        self.config = {"mode": "few-shot", "shots": 2, "example_frames": 2, "seed": 42, "prompt": "domain-aware"}

    def test_adapter_few_shot_train_and_val_without_test_split(self):
        import contextlib
        import io
        import sys
        del self.training.validation["splits"]["test"]
        for split in ("train", "val"):
            targets = self.training if split == "train" else self.dataset
            factory = Mock(side_effect=[targets, self.training])
            predictor = Mock(return_value={"raw_response": "success"})
            output = self.output / split
            with patch.dict(sys.modules, {
                "evaluation.dataset": SimpleNamespace(HandoverDataset=factory),
                "transformers": SimpleNamespace(set_seed=Mock()),
            }), patch("evaluation.evaluate.load_predictor", return_value=(predictor, {})) as load, \
                 contextlib.redirect_stdout(io.StringIO()):
                main(["--model", "smolvlm2", "--adapter", "existing-adapter", "--mode", "few-shot",
                      "--split", split, "--shots", "1", "--frames", "2", "--example-frames", "2",
                      "--limit", "1", "--output", str(output)])
            for call in factory.call_args_list:
                self.assertEqual(call.kwargs["validation_splits"], ("train", "val"))
            self.assertEqual(load.call_args.kwargs["adapter_path"], Path("existing-adapter"))
            example = predictor.call_args.kwargs["demonstrations"][0]
            self.assertEqual(example["split"], "train")
            self.assertNotEqual(example["trial_id"], targets.trials[0]["trial_id"])
            self.assertNotIn("outcome", predictor.call_args.args[0])
            self.assertEqual(json.loads((output / "config.json").read_text())["status"], "complete")

    def test_fixed_examples_saved_and_evaluated(self):
        demos = select_demonstrations(self.training, self.dataset.trials, 2)
        calls = []
        def predict(target, prompt, demonstrations):
            self.assertNotIn("outcome", target)
            self.assertIs(demonstrations, demos[R2H])
            calls.append([row["trial_id"] for row in demonstrations])
            return {"raw_response": "success", "rendered_prompt": json.dumps(few_shot_conversation(target, prompt, demonstrations))}
        metrics = run_evaluation(self.dataset, predict, self.config, self.output, demonstrations=demos)
        self.assertEqual(calls[0], calls[1])
        saved = json.loads((self.output / "config.json").read_text())
        self.assertEqual(saved["shots"], 2)
        self.assertEqual(saved["example_frames"], 2)
        self.assertEqual(saved["seed"], 42)
        self.assertEqual([row["trial_id"] for row in saved["demonstrations"][R2H]], calls[0])
        self.assertEqual(saved["completed"], 2)
        self.assertTrue(saved["recordings"]["900001"]["rendered_prompt"])
        with (self.output / "predictions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([json.loads(row["demonstration_ids"]) for row in rows], calls)
        self.assertEqual(classification_metrics(rows), metrics)

    def test_bad_demonstrations_fail_before_output(self):
        demos = select_demonstrations(self.training, self.dataset.trials, 2)
        for change in ({"split": "test"}, {"task": H2R}, {"trial_id": "900001"}, {"frames": []}):
            changed = copy.deepcopy(demos)
            changed[R2H][0].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                run_evaluation(self.dataset, Mock(), self.config, self.output, demonstrations=changed)
            self.assertFalse(self.output.exists())

    def test_zero_shot_does_not_receive_examples(self):
        predict = Mock(return_value={"raw_response": "success"})
        run_evaluation(self.dataset, predict, {}, self.output)
        self.assertEqual(len(predict.call_args.args), 2)
        self.assertEqual(predict.call_args.kwargs, {})
        self.assertNotIn("demonstrations", json.loads((self.output / "config.json").read_text()))
        with (self.output / "predictions.csv").open() as stream:
            self.assertNotIn("demonstration_ids", next(csv.DictReader(stream)))

    def test_cli_selects_once_before_model_loading_for_each_model(self):
        import contextlib
        import io
        import sys
        for name in ("qwen3vl", "smolvlm2", "internvl3"):
            output = self.output / name
            predictor = Mock(return_value={"raw_response": "success", "rendered_prompt": "conversation"})
            with patch.dict(sys.modules, {
                "evaluation.dataset": SimpleNamespace(HandoverDataset=Mock(side_effect=[self.dataset, self.training])),
                "transformers": SimpleNamespace(set_seed=Mock()),
            }), patch("evaluation.evaluate.select_demonstrations", wraps=select_demonstrations) as select, \
                 patch("evaluation.evaluate.load_predictor", return_value=(predictor, {"model_id": name})), \
                 contextlib.redirect_stdout(io.StringIO()):
                main(["--mode", "few-shot", "--model", name, "--shots", "2", "--example-frames", "2", "--frames", "4", "--limit", "2", "--output", str(output)])
            select.assert_called_once()
            self.assertTrue(all(set(row) == {"trial_id", "task"} for row in select.call_args.args[1]))
            self.assertIs(predictor.call_args_list[0].kwargs["demonstrations"], predictor.call_args_list[1].kwargs["demonstrations"])
            self.assertEqual(json.loads((output / "config.json").read_text())["model_info"]["model_id"], name)

    def test_incompatible_cli_arguments(self):
        import contextlib
        import io
        for args in (["--mode", "few-shot"], ["--shots", "1"], ["--example-frames", "2"],
                     ["--mode", "few-shot", "--shots", "0"], ["--mode", "few-shot", "--shots", "1", "--example-frames", "1"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)

    def test_all_targets_keep_independent_demonstration_counts(self):
        import contextlib
        import io
        import sys
        from evaluation.models import video_timeline
        for row, trial in zip(self.dataset.samples, self.dataset.trials):
            row.update(frames=[object()]*5, frame_indices=list(range(5)),
                       timestamps=[i/row["fps"] for i in range(5)], total_frames=5, requested_frames="all")
            trial["frame_paths"] = [object()]*5
        def predict(target, prompt, demonstrations):
            self.assertEqual(target["requested_frames"], "all")
            self.assertEqual(len(target["frames"]), 5)
            self.assertTrue(all(len(example["frames"]) == 2 for example in demonstrations))
            return {"raw_response": "success", "video": video_timeline(target)}
        for name in ("qwen3vl", "smolvlm2", "internvl3"):
            factory = Mock(side_effect=[self.dataset, self.training])
            output = self.output / name
            with patch.dict(sys.modules, {
                "evaluation.dataset": SimpleNamespace(HandoverDataset=factory),
                "transformers": SimpleNamespace(set_seed=Mock()),
            }), patch("evaluation.evaluate.load_predictor", return_value=(predict, {})), \
                 contextlib.redirect_stdout(io.StringIO()):
                main(["--model", name, "--frames", "all", "--mode", "few-shot", "--shots", "1",
                      "--example-frames", "2", "--output", str(output)])
            self.assertEqual(factory.call_args_list[0].args[2], "all")
            self.assertEqual(factory.call_args_list[1].args[2], 2)
            self.assertEqual(factory.call_args.kwargs["split_frame_counts"], {"train": 2, "val": 1, "test": 1})
            config = json.loads((output / "config.json").read_text())
            self.assertEqual((config["frames"], config["example_frames"]), ("all", 2))

    def test_insufficient_training_examples_prevent_model_load(self):
        import sys
        with patch.dict(sys.modules, {
            "evaluation.dataset": SimpleNamespace(HandoverDataset=Mock(side_effect=[self.dataset, self.training])),
            "transformers": SimpleNamespace(set_seed=Mock()),
        }), patch("evaluation.evaluate.load_predictor") as load, self.assertRaisesRegex(ValueError, "Insufficient"):
            main(["--mode", "few-shot", "--shots", "9", "--output", str(self.output)])
        load.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_mode_and_shot_counts_have_distinct_output_names(self):
        import contextlib
        import io
        import sys
        paths = []
        factory = Mock(side_effect=lambda root, split, *args, **kwargs: self.training if split == "train" else self.dataset)
        with patch.dict(sys.modules, {
            "evaluation.dataset": SimpleNamespace(HandoverDataset=factory),
            "transformers": SimpleNamespace(set_seed=Mock()),
        }), patch("evaluation.evaluate.load_predictor", return_value=(Mock(), {})), \
             patch("evaluation.evaluate.datetime") as clock, \
             patch("evaluation.evaluate.run_evaluation", return_value={"overall": {"count": 1, "accuracy": 1.0, "invalid_count": 0}}) as run, \
             contextlib.redirect_stdout(io.StringIO()):
            clock.now.return_value.strftime.return_value = "fixed-time"
            for args in ([], ["--mode", "few-shot", "--shots", "1"], ["--mode", "few-shot", "--shots", "2"]):
                main(args)
                paths.append(run.call_args.args[3])
            self.assertEqual(run.call_args.args[2]["example_frames"], 8)
        self.assertEqual(len(set(paths)), 3)
        self.assertIn("zero-shot", paths[0].name)
        self.assertIn("few-shot_minimal_val_16frames_2shots_8exampleframes", paths[2].name)

    def test_few_shot_cannot_overwrite_existing_results(self):
        demos = select_demonstrations(self.training, self.dataset.trials, 2)
        predictor = Mock(return_value={"raw_response": "success"})
        run_evaluation(self.dataset, predictor, self.config, self.output, demonstrations=demos)
        before = {path.name: path.read_bytes() for path in self.output.iterdir()}
        with self.assertRaises(FileExistsError):
            run_evaluation(self.dataset, predictor, self.config, self.output, demonstrations=demos)
        self.assertEqual(before, {path.name: path.read_bytes() for path in self.output.iterdir()})
