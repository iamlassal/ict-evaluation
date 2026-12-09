import csv
import json
from pathlib import Path
import tempfile
import tomllib
import unittest

from evaluation.annotation_templates import EVENTS, generate_templates


class AnnotationTemplateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.dataset = self.base / "dataset"
        self.output = self.base / "annotations"
        splits = self.dataset / "splits"
        splits.mkdir(parents=True)
        for split, content in (("train", "000001\n"), ("val", "000201\n"), ("test", "")):
            (splits / f"{split}.txt").write_text(content)
        trial = self.dataset / "trials" / "000201"
        frames = trial / "events_visualization"
        frames.mkdir(parents=True)
        # Gaps and non-integer FPS expose accidental renumbering/rounding.
        for index in (0, 24, 110):
            (frames / f"frame_{index:05d}.jpg").write_bytes(b"not decoded")
        (trial / "video_info.txt").write_text("fps_used: 29.97\nsource: original.mp4\n")
        # No label.json: generating templates must not require outcome labels.
        self.config = self.base / "templates.toml"
        self.write_config()

    def write_config(self, *, output=None, split="val", trial_ids=None):
        self.config.write_text(
            f"dataset = {json.dumps(str(self.dataset))}\n"
            f"output = {json.dumps(str(output or self.output))}\n"
            f"split = {json.dumps(split)}\n"
            f"trial_ids = {json.dumps(trial_ids if trial_ids is not None else ['000201'])}\n"
        )

    def snapshot(self, directory):
        return {str(p.relative_to(directory)): p.read_bytes()
                for p in directory.rglob("*") if p.is_file()}

    def test_empty_templates_preserve_source_identity_and_timing(self):
        before = self.snapshot(self.dataset)
        paths = generate_templates(self.config)
        self.assertEqual(paths, [self.output / "000201.json"])
        annotation = json.loads(paths[0].read_text())
        self.assertEqual(annotation["trial_id"], "000201")
        self.assertEqual(annotation["split"], "val")
        self.assertEqual(annotation["source"]["video_info"]["fps_used"], "29.97")
        self.assertEqual(set(annotation["events"]), set(EVENTS))
        for event in annotation["events"].values():
            self.assertEqual(event, {"status": "unknown", "frame": None,
                                     "timestamp_seconds": None, "notes": ""})
        self.assertTrue(all(value is None for value in annotation["provenance"].values()))
        self.assertIsNone(annotation["failure_cause"])
        with (self.output / "000201.frames.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([int(row["frame"]) for row in rows], [0, 24, 110])
        self.assertEqual(rows[-1]["filename"], "frame_00110.jpg")
        self.assertEqual(float(rows[-1]["timestamp_seconds"]), 110 / 29.97)
        self.assertEqual(self.snapshot(self.dataset), before)

    def test_refuses_overwrite_of_manual_work(self):
        generate_templates(self.config)
        target = self.output / "000201.json"
        target.write_text('"manually edited research annotation"\n')
        before = self.snapshot(self.output)
        with self.assertRaises(FileExistsError):
            generate_templates(self.config)
        self.assertEqual(self.snapshot(self.output), before)
        target.unlink()
        with self.assertRaises(FileExistsError):
            generate_templates(self.config)
        self.assertFalse(target.exists())

    def test_refuses_dataset_output_including_symlink(self):
        alias = self.base / "dataset_alias"
        alias.symlink_to(self.dataset, target_is_directory=True)
        before = self.snapshot(self.dataset)
        for output in (self.dataset, self.dataset / "annotations", alias / "annotations"):
            with self.subTest(output=output):
                self.write_config(output=output)
                with self.assertRaises(ValueError):
                    generate_templates(self.config)
        self.assertEqual(self.snapshot(self.dataset), before)

    def test_split_membership_and_preflight(self):
        for options in ({"split": "train"}, {"trial_ids": ["000201", "000999"]},
                        {"trial_ids": ["000201", "000201"]}, {"trial_ids": []},
                        {"trial_ids": ["../000201"]}):
            with self.subTest(options=options):
                self.write_config(**options)
                with self.assertRaises(ValueError):
                    generate_templates(self.config)
                self.assertFalse(self.output.exists())
        self.write_config()
        (self.dataset / "splits" / "test.txt").write_text("000201\n")
        with self.assertRaises(ValueError):
            generate_templates(self.config)
        self.assertFalse(self.output.exists())

    def test_supplied_config_and_illustrative_example(self):
        root = Path(__file__).resolve().parents[1]
        config = tomllib.loads((root / "annotation_templates.toml").read_text())
        self.assertEqual(config["split"], "val")
        self.assertEqual(config["trial_ids"], ["000201"])
        example = json.loads((root / "annotations" / "example.json").read_text())
        self.assertEqual(example["trial_id"], "ILLUSTRATIVE_ONLY")
        self.assertEqual({event["status"] for event in example["events"].values()},
                         {"occurred", "absent", "unknown", "not_applicable"})
        self.assertIsNone(example["events"]["giver_release"]["frame"])


if __name__ == "__main__":
    unittest.main()
