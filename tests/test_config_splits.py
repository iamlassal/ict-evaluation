"""Focused split and TOML regressions; no model downloads or training."""

from collections import Counter
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.config import parse_config_args
from evaluation.evaluate import main as evaluate, parser as evaluation_parser
from evaluation.labels import LABELS
from evaluation.splits import read_label, resolve_splits, split_settings
from evaluation.train import main as train, parser as training_parser


class SplitTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.options = {"split_mode": "generated", "split_ratios": [0.6, 0.2, 0.2], "split_seed": 17}
        self.labels = {}
        for task in LABELS:
            for outcome in range(4):
                for _ in range(10):
                    trial_id = f"{len(self.labels):06d}"
                    label = {"task": task, "outcome": outcome}
                    self.labels[trial_id] = label
                    path = self.root / "trials" / trial_id
                    path.mkdir(parents=True)
                    (path / "label.json").write_text(json.dumps(label))

    def test_deterministic_stratification_and_read_only_generation(self):
        # No frames, timing metadata or predefined files are needed to split.
        before = {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        first = resolve_splits(self.root, self.options)
        self.assertEqual(first, resolve_splits(self.root, self.options, ("train", "val")))
        self.assertNotEqual(first, resolve_splits(self.root, {**self.options, "split_seed": 18}))
        ids = [trial_id for values in first.values() for trial_id in values]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), set(self.labels))
        for split, expected in (("train", 6), ("val", 2), ("test", 2)):
            counts = Counter((self.labels[i]["task"], self.labels[i]["outcome"]) for i in first[split])
            self.assertEqual(list(sorted(counts.values())), [expected] * 8)
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob('*') if p.is_file()})

    def test_mixed_participant_groups_never_cross_splits(self):
        # Groups span directions/outcomes; integer/string IDs denote the same person.
        for index, (trial_id, label) in enumerate(self.labels.items()):
            if index % 7:
                participant = index % 5
                label["participant_id"] = participant if index % 2 else str(participant)
                (self.root / "trials" / trial_id / "label.json").write_text(json.dumps(label))
        splits = resolve_splits(self.root, self.options)
        seen = {}
        for split, ids in splits.items():
            self.assertTrue(ids)
            for trial_id in ids:
                participant = read_label(self.root, trial_id).get("participant_id")
                if participant is not None:
                    self.assertEqual(seen.setdefault(participant, split), split)

    def test_predefined_default_preserves_order_and_scope(self):
        path = self.root / "splits"
        path.mkdir()
        (path / "train.txt").write_text("000002\n000001\n")
        (path / "val.txt").write_text("000003\n")
        (path / "test.txt").write_text("not a trial ID")
        self.assertEqual(resolve_splits(self.root, validation_splits=("train", "val")),
                         {"train": ["000002", "000001"], "val": ["000003"]})
        with self.assertRaisesRegex(ValueError, "invalid trial ID"):
            resolve_splits(self.root)
        self.assertEqual(sum(map(len, resolve_splits(self.root, self.options).values())), 80)
        self.assertEqual((path / "test.txt").read_text(), "not a trial ID")

    def test_zero_ratios_sparse_strata_and_insufficient_groups(self):
        result = resolve_splits(self.root, {**self.options, "split_ratios": [1, 0, 0]})
        self.assertEqual([len(result[s]) for s in result], [80, 0, 0])
        for trial_id, label in self.labels.items():
            (self.root / "trials" / trial_id / "label.json").write_text(json.dumps({**label, "participant_id": "one"}))
        with self.assertRaisesRegex(ValueError, "Too few independent"):
            resolve_splits(self.root, self.options)
        self.assertEqual(len(resolve_splits(self.root, {**self.options, "split_ratios": [1, 0, 0]})["train"]), 80)

    def test_invalid_settings_and_labels_fail(self):
        for options in ({"split_mode": "random"}, {"split_ratios": [0.5, 0.5]},
                        {"split_ratios": [0.5, 0.5, 0.5]}, {"split_ratios": [-1, 1, 1]},
                        {"split_ratios": [float('nan'), 0, 1]}, {"split_ratios": [True, 0, 0]},
                        {"split_seed": -1}, {"split_seed": 2**32}, {"split_seed": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                split_settings(options)
        path = self.root / "trials/000000/label.json"
        for label in ({"task": "unknown", "outcome": 0},
                      {"task": next(iter(LABELS)), "outcome": 4},
                      {"task": next(iter(LABELS)), "outcome": 0, "participant_id": []}):
            path.write_text(json.dumps(label))
            with self.assertRaises(ValueError):
                resolve_splits(self.root, self.options)

    def test_membership_shared_by_dataset_training_and_all_runners(self):
        from PIL import Image
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        from evaluation.dataset import HandoverDataset
        from evaluation.train import training_datasets
        from evaluation.reasoning import main as reasoning
        from evaluation.vqa import main as vqa

        for trial_id in self.labels:
            path = self.root / "trials" / trial_id
            (path / "video_info.txt").write_text("fps_used: 20.0\n")
            frames = path / "events_visualization"
            frames.mkdir()
            for index in range(16):
                Image.new("RGB", (8, 8)).save(frames / f"frame_{index:06d}.jpg")
        expected = resolve_splits(self.root, self.options)
        training, validation = training_datasets(self.root, self.options)
        self.assertEqual(training.validation["splits"], expected)
        self.assertEqual(validation.validation["splits"], expected)
        for frames in (1, 8, "all"):
            dataset = HandoverDataset(self.root, "val", frames, split_options=self.options)
            self.assertEqual([t["trial_id"] for t in dataset.trials], expected["val"])
        # Generated training never reads held-out frames or timing metadata.
        original = Path.read_text
        def guard(path, *args, **kwargs):
            if path.name == "video_info.txt" and path.parent.name in expected["test"]:
                raise AssertionError("Held-out recording opened for training")
            return original(path, *args, **kwargs)
        with patch.object(Path, "read_text", guard):
            training_datasets(self.root, self.options)

        repository = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            # Same TOML settings drive each real entry point; only model calls
            # are mocked. Limit/frame count/prompt do not change membership.
            common = (f'dataset = {json.dumps(str(self.root))}\nsplit_mode = "generated"\n'
                      'split_ratios = [0.6, 0.2, 0.2]\nsplit_seed = 17\n')
            config_path = output / "run.toml"
            predict = Mock(return_value={"raw_response": "success"})
            with patch.dict(sys.modules, {"transformers": SimpleNamespace(set_seed=Mock())}), \
                    contextlib.redirect_stdout(io.StringIO()):
                for model, mode in (("majority", "zero-shot"), ("smolvlm2", "few-shot")):
                    destination = output / model
                    config_path.write_text(common + f'model = "{model}"\nmode = "{mode}"\n'
                        f'frames = 2\nlimit = 1\noutput = {json.dumps(str(destination))}\n'
                        + ('shots = 1\nexample_frames = 3\n' if mode == "few-shot" else ''))
                    with patch("evaluation.evaluate.load_predictor", return_value=(predict, {})):
                        evaluate(["--config", str(config_path)])
                    saved = json.loads((destination / "config.json").read_text())
                    self.assertEqual(saved["splits"], expected)
                    if mode == "few-shot":
                        for demos in saved["demonstrations"].values():
                            self.assertTrue(all(d["trial_id"] in expected["train"] for d in demos))

                for name, entry in (("reasoning", reasoning), ("vqa", vqa), ("temporal", vqa)):
                    source = (repository / f"{name}.toml").read_text()
                    source = source.replace('dataset = "dataset"', f'dataset = {json.dumps(str(self.root))}')
                    source = source.replace('split_mode = "predefined"', 'split_mode = "generated"')
                    source = source.replace('split_ratios = [0.7, 0.15, 0.15]', 'split_ratios = [0.6, 0.2, 0.2]')
                    source = source.replace('split_seed = 42', 'split_seed = 17')
                    source = source.replace('frames = 16', 'frames = 2')
                    source = source.replace(f'output = "results/{name}"', f'output = {json.dumps(str(output / name))}')
                    if name != "reasoning":
                        trial_id = expected["val"][0]
                        annotation = {"schema_version": 1, "trial_id": trial_id, "split": "val",
                            "provenance": {"definitions_version": "synthetic", "annotator": "test", "annotated_at": "test"},
                            "source": {"video_info": {"fps_used": "20.0"}, "timestamp_basis": "source_frame_index / fps_used"}}
                        (output / f"{trial_id}.json").write_text(json.dumps(annotation))
                        source = source.replace('definitions_version = ""', 'definitions_version = "synthetic"')
                        source = source.replace('trial_ids = ["000201"]', f'trial_ids = ["{trial_id}"]')
                        source = source.replace('annotations = "annotations/reviewed"', f'annotations = {json.dumps(str(output))}')
                    config_path.write_text(source)
                    module = "reasoning" if name == "reasoning" else "vqa"
                    with patch(f"evaluation.{module}.load_predictor", return_value=(predict, {"generation": {}})):
                        entry([str(config_path)])
                    saved_path = next((output / name).glob("*/config.json"))
                    self.assertEqual(json.loads(saved_path.read_text())["splits"], expected)


class ConfigTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "run.toml"

    def test_classification_toml_and_cli_equivalence(self):
        self.path.write_text('model = "smolvlm2"\nframes = "all"\nlocal_files_only = true\n'
                             'mode = "few-shot"\nshots = 2\nsplit_mode = "generated"\n'
                             'split_ratios = [0.6, 0.2, 0.2]\nsplit_seed = 9\n')
        configured = parse_config_args(evaluation_parser(), ["--config", str(self.path)])
        direct = parse_config_args(evaluation_parser(), ["--model", "smolvlm2", "--frames", "all",
            "--local-files-only", "--mode", "few-shot", "--shots", "2", "--split-mode", "generated",
            "--split-ratios", "0.6", "0.2", "0.2", "--split-seed", "9"])
        for key, value in vars(direct).items():
            if key not in ("config", "configuration_toml"):
                self.assertEqual(getattr(configured, key), value)
        override = parse_config_args(evaluation_parser(), ["--config", str(self.path), "--frames", "8"])
        self.assertEqual(override.frames, 8)

    def test_invalid_config_uses_existing_cli_validation(self):
        for text in ('frames = 0', 'frames = 1.5', 'model = "unknown"', 'mode = "few-shot"',
                     'shots = 2', 'model = "qwen3vl"\nadapter = "adapter"', 'seed = -1',
                     'local_files_only = "true"', 'frames = true', 'typo = 1',
                     'split_ratios = [0.5, 0.5, 0.5]', 'split_seed = -1'):
            self.path.write_text(text)
            with self.subTest(text=text), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                evaluate(["--config", str(self.path)])

    def test_training_actions_validation_and_execution(self):
        self.path.write_text('check_environment = true')
        with patch("evaluation.train.environment_report", return_value={"errors": []}) as report, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(train(["--config", str(self.path)]), 0)
        report.assert_called_once_with(check_runtime=True)
        for text in ('train = true\ndevice = "cpu"', 'smoke_test = true\ntrain = true',
                     'smoke_test = true\nsmoke_steps = 0', 'train = false', 'rank = 16'):
            self.path.write_text(text)
            with self.subTest(text=text), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                train(["--config", str(self.path)])
        self.path.write_text('smoke_test = true\ndevice = "cpu"\nsmoke_steps = 1')
        with patch("evaluation.train.environment_report", return_value={"errors": []}), \
                patch("evaluation.train.run", return_value={"status": "complete"}) as run, \
                contextlib.redirect_stdout(io.StringIO()):
            train(["--config", str(self.path)])
        self.assertTrue(run.call_args.args[0].smoke_test)
        self.assertEqual(run.call_args.args[0].smoke_steps, 1)

    def test_shipped_configuration_parses(self):
        root = Path(__file__).resolve().parents[1]
        for parser, name in ((evaluation_parser, "classification/default"), (training_parser, "lora/smoke")):
            args = parse_config_args(parser(), ["--config", str(root / f"configs/{name}.toml")])
            self.assertEqual(args.split_mode, "predefined")
            self.assertIn("#", args.configuration_toml)


if __name__ == "__main__":
    unittest.main()
