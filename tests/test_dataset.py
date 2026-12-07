import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from torch.utils.data import Dataset

from evaluation.dataset import HandoverDataset, read_splits, uniform_indices, validate_dataset
from evaluation.labels import LABELS
from evaluation.evaluate import main
from evaluation.metrics import classification_metrics, majority_baseline

R2H, H2R = LABELS


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "splits").mkdir()
        for split, trial_id in (("train", "000001"), ("val", "000002"), ("test", "000003")):
            (self.root / "splits" / f"{split}.txt").write_text(f"\n{trial_id}\n\n")
            trial = self.root / "trials" / trial_id
            (trial / "events_visualization").mkdir(parents=True)
            (trial / "label.json").write_text(json.dumps({"task": R2H, "outcome": 2}))
            (trial / "video_info.txt").write_text("fps_used: 20.0\nframe_interval_us: 50000.0\nresolution: 8x6\n")
            # Create out of order to verify ordering follows frame indices.
            for index in reversed(range(20)):
                Image.new("RGB", (8, 6), (index * 10, 0, 0)).save(trial / "events_visualization" / f"frame_{index:06d}.jpg")
        self.trial = self.root / "trials" / "000002"

    def test_split_reading_preserves_ids_and_ignores_blank_lines(self):
        self.assertEqual(read_splits(self.root), {"train": ["000001"], "val": ["000002"], "test": ["000003"]})

    def test_adapter_few_shot_does_not_open_test_split(self):
        import contextlib
        import io
        import sys
        from types import SimpleNamespace
        from unittest.mock import Mock
        original = Path.read_text
        def guarded(path, *args, **kwargs):
            if path.name == "test.txt" or "000003" in path.parts:
                raise AssertionError("Test data opened during adapter validation")
            return original(path, *args, **kwargs)
        predictor = Mock(return_value={"raw_response": "success"})
        with patch.object(Path, "read_text", guarded), \
             patch("evaluation.evaluate.load_predictor", return_value=(predictor, {})), \
             patch.dict(sys.modules, {"transformers": SimpleNamespace(set_seed=Mock())}), \
             contextlib.redirect_stdout(io.StringIO()):
            main(["--dataset", str(self.root), "--model", "smolvlm2", "--adapter", "adapter",
                  "--mode", "few-shot", "--shots", "1", "--frames", "2", "--example-frames", "2",
                  "--limit", "1", "--output", str(self.root / "new-output")])
        self.assertEqual(predictor.call_args.kwargs["demonstrations"][0]["trial_id"], "000001")

    def test_duplicate_detection(self):
        (self.root / "splits/train.txt").write_text("000001\n000001\n")
        with self.assertRaisesRegex(ValueError, "duplicate.*000001"):
            read_splits(self.root)

    def test_overlap_detection(self):
        (self.root / "splits/test.txt").write_text("000001\n")
        with self.assertRaisesRegex(ValueError, "overlap.*train.*test"):
            read_splits(self.root)

    def test_missing_split_and_invalid_id(self):
        path = self.root / "splits/test.txt"
        path.unlink()
        with self.assertRaisesRegex(ValueError, "test.txt"):
            read_splits(self.root)
        path.write_text("../000001\n")
        with self.assertRaisesRegex(ValueError, "invalid trial ID"):
            read_splits(self.root)

    def test_trial_discovery_and_sample(self):
        dataset = HandoverDataset(self.root, "val", 4)
        self.assertIsInstance(dataset, Dataset)
        self.assertEqual(len(dataset), 1)
        sample = dataset[0]
        self.assertEqual(sample["trial_id"], "000002")
        self.assertEqual((sample["task"], sample["outcome"]), (R2H, 2))
        self.assertEqual(sample["frame_indices"], [0, 6, 12, 19])
        self.assertEqual(sample["timestamps"], [0.0, 0.3, 0.6, 0.95])
        self.assertEqual(sample["fps"], 20.0)
        self.assertEqual(sample["total_frames"], 20)
        self.assertEqual(len(sample["frames"]), 4)
        for image, index in zip(sample["frames"], sample["frame_indices"]):
            self.assertIsInstance(image, Image.Image)
            self.assertEqual(image.mode, "RGB")
            self.assertAlmostEqual(image.getpixel((0, 0))[0], index * 10, delta=3)
        # Images are usable after the source files have been closed.
        self.assertEqual(sample["frames"][0].size, (8, 6))

    def test_default_sampling(self):
        sample = HandoverDataset(self.root)[0]
        self.assertEqual(len(sample["frames"]), 16)
        self.assertEqual(sample["frame_indices"][0], 0)
        self.assertEqual(sample["frame_indices"][-1], 19)

    def test_uniform_sampling_edges(self):
        self.assertEqual(uniform_indices(10, 4), [0, 3, 6, 9])
        self.assertEqual(uniform_indices(5, 3), [0, 2, 4])
        self.assertEqual(uniform_indices(4, 4), [0, 1, 2, 3])
        self.assertEqual(uniform_indices(10, 1), [0])
        self.assertEqual(uniform_indices(1, 1), [0])
        self.assertEqual(uniform_indices(19), uniform_indices(19))
        for total, count in ((2, 3), (0, 1), (10, 0), (10, -1), (10, 2.5), (10, True)):
            with self.subTest(total=total, count=count), self.assertRaises(ValueError):
                uniform_indices(total, count)

    def test_arbitrary_counts_and_all(self):
        import numpy as np
        for count in (1, 2, 3, 8, 16, 32, 64, 67, 101):
            indices = uniform_indices(101, count)
            self.assertEqual(indices, np.linspace(0, 100, count, dtype=np.int64).tolist())
            self.assertEqual(len(set(indices)), count)
            self.assertEqual(indices[0], 0)
            if count > 1:
                self.assertEqual(indices[-1], 100)
        for total in (1, 3, 64, 79):
            self.assertEqual(uniform_indices(total, "all"), list(range(total)))
        for count in ("ALL", "8", "", None):
            with self.assertRaises(ValueError):
                uniform_indices(20, count)
        with self.assertRaises(ValueError):
            uniform_indices(0, "all")

    def test_all_preserves_variable_length_recordings(self):
        (self.root / "splits/val.txt").write_text("000002\n000003\n")
        (self.root / "splits/test.txt").write_text("")
        for frame in (self.root / "trials/000003/events_visualization").glob("*.jpg"):
            if int(frame.stem.split("_")[1]) >= 3:
                frame.unlink()
        dataset = HandoverDataset(self.root, "val", "all")
        for sample, count in zip(dataset, (20, 3)):
            self.assertEqual(sample["requested_frames"], "all")
            self.assertEqual(sample["total_frames"], count)
            self.assertEqual(sample["frame_indices"], list(range(count)))
            self.assertEqual(sample["timestamps"], [i/20 for i in range(count)])
            self.assertEqual(sample["fps"], 20)
            for frame, index in zip(sample["frames"], sample["frame_indices"]):
                self.assertAlmostEqual(frame.getpixel((0, 0))[0], index * 10, delta=3)

    def test_missing_trial(self):
        (self.root / "splits/val.txt").write_text("999999\n")
        with self.assertRaisesRegex(ValueError, "Missing trial directory.*999999"):
            HandoverDataset(self.root)

    def test_missing_metadata(self):
        for name in ("label.json", "video_info.txt"):
            with self.subTest(name=name):
                path = self.trial / name
                original = path.read_bytes()
                path.unlink()
                with self.assertRaisesRegex(ValueError, f"000002.*{name}"):
                    HandoverDataset(self.root)
                path.write_bytes(original)

    def test_invalid_labels(self):
        for label in ({"task": R2H, "outcome": x} for x in (-1, 4, "2", True, 2.0, None)):
            with self.subTest(label=label):
                (self.trial / "label.json").write_text(json.dumps(label))
                with self.assertRaisesRegex(ValueError, "000002.*Invalid outcome"):
                    HandoverDataset(self.root)
        (self.trial / "label.json").write_text('{"task": "other", "outcome": 0}')
        with self.assertRaisesRegex(ValueError, "Unknown handover direction"):
            HandoverDataset(self.root)

    def test_both_directions(self):
        (self.trial / "label.json").write_text(json.dumps({"task": H2R, "outcome": 2}))
        self.assertEqual(HandoverDataset(self.root)[0]["task"], H2R)

    def test_unreadable_metadata(self):
        for contents in ("{", "[]", "{}"):
            with self.subTest(contents=contents):
                (self.trial / "label.json").write_text(contents)
                with self.assertRaisesRegex(ValueError, "000002.*metadata"):
                    HandoverDataset(self.root)

    def test_invalid_fps(self):
        for contents in ("", "fps_used: 0", "fps_used: -1", "fps_used: nan", "fps_used: inf", "fps_used: abc", "fps_used: 20\nframe_interval_us: 1000", "fps_used: 20\nfps_used: 30"):
            with self.subTest(contents=contents):
                (self.trial / "video_info.txt").write_text(contents)
                with self.assertRaisesRegex(ValueError, "000002.*metadata"):
                    HandoverDataset(self.root)

    def test_insufficient_frames(self):
        with self.assertRaisesRegex(ValueError, "Insufficient frames.*21.*20"):
            HandoverDataset(self.root, num_frames=21)

    def test_no_frames_and_frame_gap(self):
        frames = self.trial / "events_visualization"
        (frames / "frame_000002.jpg").unlink()
        with self.assertRaisesRegex(ValueError, "000002.*contiguous"):
            HandoverDataset(self.root)
        for path in frames.iterdir():
            path.unlink()
        with self.assertRaisesRegex(ValueError, "000002.*no event JPEG"):
            HandoverDataset(self.root)

    def test_corrupt_frame(self):
        (self.trial / "events_visualization/frame_000001.jpg").write_text("not a JPEG")
        with self.assertRaisesRegex(ValueError, "000002.*invalid event frames"):
            HandoverDataset(self.root)

    def test_other_splits_are_validated(self):
        (self.root / "trials/000003/label.json").unlink()
        with self.assertRaisesRegex(ValueError, "000003.*label.json"):
            HandoverDataset(self.root, "val")

    def test_participant_limitation_and_overlap(self):
        result = validate_dataset(self.root)
        self.assertEqual(result["participant_check"], "incomplete")
        self.assertEqual(len(result["missing_participant_ids"]), 3)
        for index, trial_id in enumerate(("000001", "000002", "000003")):
            (self.root / "trials" / trial_id / "label.json").write_text(json.dumps({"task": R2H, "outcome": 0, "participant_id": index}))
        self.assertEqual(validate_dataset(self.root)["participant_check"], "complete")
        (self.trial / "label.json").write_text(json.dumps({"task": R2H, "outcome": 0, "participant_id": "0"}))
        with self.assertRaisesRegex(ValueError, "Participant overlap"):
            validate_dataset(self.root)

    def test_unreferenced_trials_reported_without_modification(self):
        (self.root / "trials/000000").mkdir()
        before = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        result = validate_dataset(self.root)
        HandoverDataset(self.root)[0]
        self.assertEqual(result["unreferenced_trials"], ["000000"])
        after = {p.relative_to(self.root): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_invalid_split_and_sampling_config(self):
        with self.assertRaisesRegex(ValueError, "Unknown split"):
            HandoverDataset(self.root, "validation")
        with self.assertRaisesRegex(ValueError, "positive integer"):
            HandoverDataset(self.root, num_frames=0)

    def test_baseline_with_real_datasets(self):
        train = HandoverDataset(self.root, "train")
        val = HandoverDataset(self.root, "val")
        records = majority_baseline(train, val)
        self.assertEqual(records[0]["predicted"], "no_grasp")
        self.assertEqual(classification_metrics(records)["overall"]["accuracy"], 1.0)

    def test_independent_target_and_demonstration_frame_counts(self):
        for trial_id, count in (("000001", 8), ("000003", 1)):
            for frame in (self.root / "trials" / trial_id / "events_visualization").glob("*.jpg"):
                if int(frame.stem.split("_")[1]) >= count:
                    frame.unlink()
        required = {"train": 8, "val": 16, "test": 1}
        target = HandoverDataset(self.root, "val", 16, split_frame_counts=required)[0]
        example = HandoverDataset(self.root, "train", 8, split_frame_counts=required)[0]
        self.assertEqual(len(target["frames"]), 16)
        self.assertEqual(example["frame_indices"], list(range(8)))
        self.assertEqual(example["timestamps"], [i/20 for i in range(8)])
        with self.assertRaises(ValueError):
            HandoverDataset(self.root, "val", 16)  # Existing zero-shot validation.
        with self.assertRaises(ValueError):
            HandoverDataset(self.root, "train", 16, split_frame_counts=required)

    def test_cli_dataset_to_results_repeats_frames_and_demonstrations(self):
        import contextlib
        import csv
        import io
        from evaluation.models import video_timeline
        from evaluation.prompts import few_shot_conversation

        def predict(target, prompt, demonstrations=()):
            self.assertNotIn("outcome", target)
            self.assertEqual(target["frame_indices"], [0, 6, 12, 19])
            self.assertTrue(all(isinstance(frame, Image.Image) for frame in target["frames"]))
            if demonstrations:
                self.assertEqual(demonstrations[0]["trial_id"], "000001")
                self.assertEqual(demonstrations[0]["frame_indices"], [0, 19])
                self.assertEqual(demonstrations[0]["split"], "train")
            return {"raw_response": "no_grasp", "video": video_timeline(target),
                    "rendered_prompt": json.dumps(few_shot_conversation(target, prompt, demonstrations)) if demonstrations else prompt}

        for model in ("qwen3vl", "smolvlm2", "internvl3"):
            for mode in ("zero-shot", "few-shot"):
                configs, predictions = [], []
                for repeat in range(2):
                    output = self.root / f"{model}_{mode}_{repeat}"
                    args = ["--dataset", str(self.root), "--model", model, "--mode", mode,
                            "--frames", "4", "--limit", "1", "--seed", "42", "--output", str(output)]
                    if mode == "few-shot":
                        args += ["--shots", "1", "--example-frames", "2"]
                    # Only model loading is replaced; Dataset, sampling,
                    # selection, prompt construction and persistence are real.
                    with patch("evaluation.evaluate.load_predictor", return_value=(predict, {"model_id": model})), \
                         contextlib.redirect_stdout(io.StringIO()):
                        main(args)
                    configs.append(json.loads((output / "config.json").read_text()))
                    with (output / "predictions.csv").open(newline="") as stream:
                        rows = list(csv.DictReader(stream))
                    predictions.append(rows)
                    self.assertEqual(json.loads((output / "metrics.json").read_text()), classification_metrics(rows))
                self.assertEqual(predictions[0], predictions[1])
                for key in ("trial_ids", "recordings", "demonstrations", "generation", "seed"):
                    self.assertEqual(configs[0].get(key), configs[1].get(key))

    def test_majority_cli_with_real_dataset_does_not_sample_frames(self):
        import contextlib
        import io
        output = self.root / "baseline"
        with patch.object(HandoverDataset, "__getitem__", side_effect=AssertionError("baseline must not load sampled images")), \
             contextlib.redirect_stdout(io.StringIO()):
            main(["--model", "majority", "--dataset", str(self.root), "--output", str(output)])
        self.assertEqual(json.loads((output / "metrics.json").read_text())["overall"]["accuracy"], 1.0)


if __name__ == "__main__":
    unittest.main()
