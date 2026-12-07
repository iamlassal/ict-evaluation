from collections import Counter
import re
import unittest

from evaluation.labels import LABELS
from evaluation.prompts import PROMPT_STRATEGIES, classification_prompt, minimal_prompt, normalize_response


class PromptTests(unittest.TestCase):
    def test_minimal_baseline_exact_text(self):
        expected = {
            "robot to human handover": (
                "The robot hands an object to the human. Classify the outcome of this robot to human handover.\n"
                "Valid labels: success, no_approach, no_grasp, drop.\n"
                "Respond with exactly one label and no explanation."
            ),
            "human to robot handover": (
                "The human hands an object to the robot. Classify the outcome of this human to robot handover.\n"
                "Valid labels: success, no_approach, no_release, drop.\n"
                "Respond with exactly one label and no explanation."
            ),
        }
        for task, text in expected.items():
            self.assertEqual(minimal_prompt(task), text)
            self.assertEqual(classification_prompt(task), text)
            self.assertEqual(classification_prompt(task, "minimal"), text)

    def test_all_strategies_both_directions(self):
        self.assertEqual(PROMPT_STRATEGIES, ("minimal", "domain-aware", "observation-guided"))
        all_labels = set().union(*LABELS.values())
        pattern = r"\b(?:" + "|".join(sorted(all_labels)) + r")\b"
        for task, labels in LABELS.items():
            prompts = []
            for strategy in PROMPT_STRATEGIES:
                with self.subTest(task=task, strategy=strategy):
                    prompt = classification_prompt(task, strategy)
                    self.assertEqual(prompt, classification_prompt(task, strategy))
                    self.assertEqual(Counter(re.findall(pattern, prompt)), Counter(labels))
                    self.assertIn(task, prompt)
                    self.assertEqual(prompt.splitlines()[-1], "Respond with exactly one label and no explanation.")
                    prompts.append(prompt)
            self.assertEqual(len(set(prompts)), 3)

    def test_domain_representation_and_direction_definitions(self):
        for task in LABELS:
            prompt = classification_prompt(task, "domain-aware")
            self.assertIn("brightness-change events rather than conventional RGB video", prompt)
            self.assertIn("Red and green pixels represent different event polarities.", prompt)
            self.assertIn("Black regions indicate little or no recorded event activity.", prompt)
            self.assertIn("Stationary objects may be difficult to observe.", prompt)
            self.assertNotIn("positive", prompt)
            self.assertNotIn("negative", prompt)
        self.assertIn("no_grasp: The human does not grasp the object.", classification_prompt("robot to human handover", "domain-aware"))
        self.assertIn("no_release: The human does not release the object.", classification_prompt("human to robot handover", "domain-aware"))

    def test_observation_guidance(self):
        for task in LABELS:
            prompt = classification_prompt(task, "observation-guided")
            for cue in ("approaches", "interacts", "grasping", "release", "transferred", "falls", "visibly supported", "visual evidence"):
                self.assertIn(cue, prompt)
            self.assertIn("without assuming that the handover completed", prompt)

    def test_strategy_rejects_unknown_settings_and_ground_truth(self):
        for strategy in PROMPT_STRATEGIES:
            with self.subTest(strategy=strategy):
                with self.assertRaises(ValueError):
                    classification_prompt("unknown", strategy)
                with self.assertRaises(TypeError):
                    classification_prompt("robot to human handover", strategy, outcome=2)
        with self.assertRaises(ValueError):
            classification_prompt("robot to human handover", "custom")

    def test_direction_labels_and_determinism(self):
        for task, labels in LABELS.items():
            prompt = minimal_prompt(task)
            self.assertEqual(prompt, minimal_prompt(task))
            self.assertIn(task, prompt)
            self.assertIn(", ".join(labels), prompt)
            self.assertIn("exactly one label", prompt)
            wrong_label = "no_release" if "no_grasp" in labels else "no_grasp"
            self.assertNotIn(wrong_label, prompt)
            self.assertNotIn("polarity", prompt)

    def test_no_outcome_input(self):
        # The prompt API accepts only a direction, never a sample or label.
        with self.assertRaises(TypeError):
            minimal_prompt(next(iter(LABELS)), outcome=2)

    def test_normalization_of_labels(self):
        for task, labels in LABELS.items():
            for label in labels:
                for text in (label, label.upper(), f" \n{label}.\n"):
                    self.assertEqual(normalize_response(text, task), label)

    def test_ambiguous_or_incompatible_responses(self):
        task = "robot to human handover"
        for text in ("", "2", "no_release", "no grasp", "not success", "success or drop",
                     "success\ndrop", "It is success.", "drop, because it fell", '"success"',
                     "```success```", "success..", "no_grasp/drop"):
            with self.subTest(text=text):
                self.assertEqual(normalize_response(text, task), "invalid")

    def test_unknown_direction(self):
        with self.assertRaises(ValueError):
            minimal_prompt("unknown")
        with self.assertRaises(ValueError):
            normalize_response("success", "unknown")
