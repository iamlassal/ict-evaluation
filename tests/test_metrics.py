import csv
import io
import json
import subprocess
import sys
import unittest
from types import SimpleNamespace

from evaluation.labels import LABELS, outcome_label
from evaluation.metrics import classification_metrics, majority_baseline

R2H, H2R = LABELS


def record(expected, predicted, task=R2H):
    return {"trial_id": "000001", "task": task, "expected": expected, "predicted": predicted}


class MetricsTests(unittest.TestCase):
    def test_direction_specific_annotation(self):
        self.assertEqual(outcome_label(R2H, 2), "no_grasp")
        self.assertEqual(outcome_label(H2R, 2), "no_release")
        for value in (-1, 4, "2", 2.0, True, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                outcome_label(R2H, value)

    def test_perfect_predictions(self):
        records = [record(label, label, task) for task, labels in LABELS.items() for label in labels]
        scores = classification_metrics(records)
        for group in (scores["overall"], *scores["by_direction"].values()):
            for name in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
                self.assertEqual(group[name], 1.0)
        self.assertEqual(scores["overall"]["count"], 8)
        self.assertEqual(scores["overall"]["binary"]["tp"], 6)
        self.assertEqual(scores["overall"]["binary"]["tn"], 2)

    def test_hand_calculated_metrics(self):
        records = [record("success", "success"), record("success", "no_approach"),
                   record("no_approach", "no_approach"), record("no_grasp", "drop"),
                   record("drop", "invalid"), record("drop", "drop")]
        scores = classification_metrics(records)["by_direction"][R2H]
        self.assertEqual(scores["accuracy"], 0.5)
        self.assertAlmostEqual(scores["macro_precision"], 0.5)
        self.assertAlmostEqual(scores["macro_recall"], 0.5)
        self.assertAlmostEqual(scores["macro_f1"], 11 / 24)
        self.assertEqual(scores["per_class"]["success"], {"precision": 1.0, "recall": 0.5, "f1": 2/3, "support": 2})
        self.assertEqual(scores["confusion_matrix"]["values"], [[1,1,0,0,0], [0,1,0,0,0], [0,0,0,1,0], [0,0,0,1,1]])
        self.assertEqual(scores["confusion_matrix"]["columns"], [*LABELS[R2H], "invalid"])
        self.assertEqual(scores["prediction_distribution"], {"success": 1, "no_approach": 2, "no_grasp": 0, "drop": 2, "invalid": 1})
        binary = scores["binary"]
        self.assertEqual([binary[x] for x in ("tp", "fp", "tn", "fn")], [3, 1, 1, 1])
        self.assertEqual(binary["precision"], 0.75)
        self.assertEqual(binary["recall"], 0.75)
        self.assertEqual(binary["f1"], 0.75)

    def test_all_success_predictions(self):
        scores = classification_metrics([record(label, "success") for label in LABELS[R2H]])["by_direction"][R2H]
        self.assertEqual(scores["accuracy"], 0.25)
        self.assertEqual(scores["macro_precision"], 1/16)
        self.assertEqual(scores["macro_recall"], 0.25)
        self.assertEqual(scores["macro_f1"], 0.1)
        self.assertEqual(scores["confusion_matrix"]["values"], [[1,0,0,0,0]] * 4)
        self.assertEqual([scores["binary"][x] for x in ("tp", "fp", "tn", "fn")], [0, 0, 1, 3])
        self.assertEqual(scores["binary"]["precision"], 0.0)
        self.assertEqual(scores["binary"]["recall"], 0.0)

    def test_wrong_failure_subtype_is_detected(self):
        scores = classification_metrics([record("no_grasp", "drop")])["overall"]
        self.assertEqual(scores["accuracy"], 0.0)
        self.assertEqual(scores["binary"]["tp"], 1)
        self.assertEqual(scores["binary"]["f1"], 1.0)

    def test_invalid_predictions(self):
        records = [record("success", "unclear"), record("drop", "invalid"), record("no_grasp", "no_release")]
        scores = classification_metrics(records)["overall"]
        self.assertEqual(scores["invalid_count"], 3)
        self.assertEqual(scores["accuracy"], 0.0)
        binary = scores["binary"]
        self.assertEqual([binary[x] for x in ("tp", "fp", "tn", "fn")], [0, 0, 0, 2])
        self.assertEqual(binary["invalid_on_success"], 1)
        self.assertEqual(binary["invalid_on_failure"], 2)
        self.assertEqual(binary["coverage"], 0.0)
        self.assertEqual(binary["accuracy"], 0.0)
        self.assertEqual(sum(binary[x] for x in ("tp", "fp", "tn", "fn", "invalid_on_success")), scores["count"])
        self.assertEqual(records[0]["predicted"], "unclear")

    def test_invalid_on_success_is_not_a_false_detection(self):
        scores = classification_metrics([record("success", "invalid"), record("drop", "drop")])["overall"]
        self.assertEqual(scores["binary"]["fp"], 0)
        self.assertEqual(scores["binary"]["precision"], 1.0)
        self.assertEqual(scores["binary"]["accuracy"], 0.5)
        self.assertEqual(scores["binary"]["coverage"], 0.5)

    def test_five_label_overall_space(self):
        scores = classification_metrics([record("no_grasp", "no_grasp"), record("no_release", "no_release", H2R)])
        self.assertEqual(scores["overall"]["confusion_matrix"]["rows"], ["success", "no_approach", "no_grasp", "no_release", "drop"])
        self.assertEqual(scores["overall"]["macro_f1"], 2/5)
        self.assertEqual(scores["by_direction"][R2H]["macro_f1"], 1/4)
        self.assertNotIn("no_release", scores["by_direction"][R2H]["per_class"])
        self.assertNotIn("no_grasp", scores["by_direction"][H2R]["per_class"])

    def test_empty_inputs_and_zero_denominators(self):
        scores = classification_metrics([])
        for group in (scores["overall"], *scores["by_direction"].values()):
            self.assertEqual(group["count"], 0)
            self.assertEqual(group["accuracy"], 0.0)
            self.assertEqual(group["macro_f1"], 0.0)
            self.assertEqual(group["binary"]["f1"], 0.0)
        json.dumps(scores, allow_nan=False)

    def test_invalid_ground_truth_is_rejected(self):
        for entry in (record("no_release", "success"), record("invalid", "success"), record("success", "success", "unknown")):
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                classification_metrics([entry])

    def test_json_and_csv_round_trip(self):
        records = [dict(record("success", "drop"), raw_response="drop\n, explanation"), record("drop", "invalid")]
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=["trial_id", "task", "expected", "predicted", "raw_response"])
        writer.writeheader()
        writer.writerows(records)
        buffer.seek(0)
        loaded = list(csv.DictReader(buffer))
        self.assertEqual(loaded[0]["trial_id"], "000001")
        self.assertEqual(loaded[0]["raw_response"], records[0]["raw_response"])
        metrics = classification_metrics(records)
        self.assertEqual(classification_metrics(loaded), metrics)
        self.assertEqual(json.loads(json.dumps(metrics, allow_nan=False)), metrics)

    def test_no_model_or_numeric_dependency_imports(self):
        result = subprocess.run([sys.executable, "-c", "import sys; from evaluation.metrics import classification_metrics; classification_metrics([]); assert not any(x in sys.modules for x in ('torch', 'transformers', 'numpy', 'PIL'))"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class BaselineTests(unittest.TestCase):
    def dataset(self, split, examples):
        return SimpleNamespace(split=split, trials=[{"trial_id": f"{i:06d}", "task": task, "outcome": outcome} for i, (task, outcome) in enumerate(examples)])

    def test_direction_majorities_and_scoring(self):
        train = self.dataset("train", [(R2H, 2), (R2H, 2), (R2H, 0), (H2R, 2), (H2R, 2), (H2R, 3)])
        targets = self.dataset("val", [(R2H, 0), (H2R, 2)])
        records = majority_baseline(train, targets)
        self.assertEqual([r["predicted"] for r in records], ["no_grasp", "no_release"])
        self.assertEqual([r["correct"] for r in records], [False, True])
        self.assertEqual(records[0]["trial_id"], "000000")
        self.assertEqual(classification_metrics(records)["overall"]["accuracy"], 0.5)

    def test_no_target_label_leakage(self):
        train = self.dataset("train", [(R2H, 1), (R2H, 1), (R2H, 0)])
        for outcome in range(4):
            targets = self.dataset("test", [(R2H, outcome)] * 10)
            self.assertEqual({r["predicted"] for r in majority_baseline(train, targets)}, {"no_approach"})

    def test_wrong_training_split_rejected(self):
        for split in ("val", "test"):
            with self.subTest(split=split), self.assertRaisesRegex(ValueError, "train split"):
                majority_baseline(self.dataset(split, [(R2H, 0)]), self.dataset("test", [(R2H, 0)]))

    def test_ties_choose_lowest_outcome_id(self):
        train = self.dataset("train", [(R2H, 3), (R2H, 1)])
        self.assertEqual(majority_baseline(train, self.dataset("val", [(R2H, 0)]))[0]["predicted"], "no_approach")

    def test_missing_training_direction(self):
        with self.assertRaisesRegex(ValueError, "No training examples"):
            majority_baseline(self.dataset("train", [(R2H, 0)]), self.dataset("val", [(H2R, 0)]))


if __name__ == "__main__":
    unittest.main()
