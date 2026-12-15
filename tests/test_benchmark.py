"""Unit tests for Dusheng-benchmark."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from dusheng_bench.metrics import (
    binomial_upper_tail_pvalue,
    evaluate_predictions,
    max_blind_exact_match_prob,
)
from dusheng_bench.prompts import build_user_prompt, parse_model_response
from dusheng_bench.registry import OmniModelRegistry
from dusheng_bench.runner import main as runner_main
from dusheng_bench.schema import (
    BenchmarkValidationError,
    DiceVideoSample,
    NonOmniModelError,
    OmniModelSpec,
    PredictionRecord,
    load_manifest,
)


class OmniPolicyTests(unittest.TestCase):
    def test_default_registry_loads_only_omni_models(self) -> None:
        registry = OmniModelRegistry.from_file()
        models = registry.list_models()
        self.assertGreaterEqual(len(models), 5)
        for model in models:
            self.assertTrue(model.is_omni)
            self.assertIn("video", model.modalities)
            self.assertIn("audio", model.modalities)

    def test_rejects_non_omni_flag(self) -> None:
        with self.assertRaises(NonOmniModelError):
            OmniModelSpec.from_dict(
                {
                    "key": "vision-only-vlm",
                    "provider": "openai_compatible",
                    "model_id": "some-vlm",
                    "is_omni": False,
                    "modalities": ["video", "audio", "text"],
                }
            )

    def test_rejects_vision_only_without_audio(self) -> None:
        with self.assertRaises(NonOmniModelError):
            OmniModelSpec.from_dict(
                {
                    "key": "no-audio-model",
                    "provider": "openai_compatible",
                    "model_id": "vision-only",
                    "is_omni": True,
                    "modalities": ["video", "text"],
                }
            )

    def test_rejects_unregistered_model_lookup(self) -> None:
        registry = OmniModelRegistry.from_file()
        with self.assertRaises(NonOmniModelError):
            registry.get("gpt-4-text-only")


class ManifestValidationTests(unittest.TestCase):
    def test_example_manifest_is_valid(self) -> None:
        example_path = Path(__file__).resolve().parents[1] / "data" / "manifest.example.jsonl"
        samples = load_manifest(example_path, check_files=False)
        self.assertEqual(len(samples), 3)
        self.assertEqual(samples[0].num_dice, 1)
        self.assertEqual(samples[2].num_dice, 3)

    def test_rejects_invalid_face_range(self) -> None:
        sample = DiceVideoSample(
            id="bad_01",
            video_path="videos/bad.mp4",
            num_dice=1,
            ground_truth_faces=(7,),
            ground_truth_total=7,
        )
        with self.assertRaises(BenchmarkValidationError):
            sample.validate()

    def test_rejects_total_mismatch(self) -> None:
        sample = DiceVideoSample(
            id="bad_02",
            video_path="videos/bad.mp4",
            num_dice=2,
            ground_truth_faces=(2, 5),
            ground_truth_total=8,
        )
        with self.assertRaises(BenchmarkValidationError):
            sample.validate()


class PromptAndParsingTests(unittest.TestCase):
    def test_parse_strict_json_multi_dice(self) -> None:
        raw = '{"faces": [6, 1, 4], "total": 11, "confidence": 0.72, "reasoning": "three distinct clicks"}'
        parsed = parse_model_response(raw, num_dice=3)
        self.assertTrue(parsed.valid)
        self.assertEqual(parsed.faces, [1, 4, 6])
        self.assertEqual(parsed.total, 11)
        self.assertAlmostEqual(parsed.confidence or 0.0, 0.72)

    def test_parse_fenced_json_single_die(self) -> None:
        raw = '```json\n{"faces": [5], "total": 5, "confidence": 0.9}\n```'
        parsed = parse_model_response(raw, num_dice=1)
        self.assertTrue(parsed.valid)
        self.assertEqual(parsed.faces, [5])
        self.assertEqual(parsed.total, 5)

    def test_parse_plain_digit_fallback_single_die(self) -> None:
        parsed = parse_model_response("The final pip value is 3.", num_dice=1)
        self.assertTrue(parsed.valid)
        self.assertEqual(parsed.faces, [3])

    def test_rejects_out_of_range_prediction(self) -> None:
        parsed = parse_model_response('{"faces": [0], "total": 0}', num_dice=1)
        self.assertFalse(parsed.valid)

    def test_build_user_prompt_mentions_dice_count(self) -> None:
        sample = DiceVideoSample(
            id="s1",
            video_path="v.mp4",
            num_dice=3,
            ground_truth_faces=(1, 2, 3),
            ground_truth_total=6,
        )
        prompt = build_user_prompt(sample)
        self.assertIn("3 standard 6-sided dice", prompt)


class MetricsAndRunnerTests(unittest.TestCase):
    def test_blind_chance_probabilities(self) -> None:
        self.assertAlmostEqual(max_blind_exact_match_prob(1), 1 / 6)
        self.assertAlmostEqual(max_blind_exact_match_prob(2), 2 / 36)
        self.assertAlmostEqual(max_blind_exact_match_prob(3), 6 / 216)

    def test_binomial_pvalue(self) -> None:
        # 10/10 hits on 1/6 chance should have vanishingly small p-value
        p_val = binomial_upper_tail_pvalue(10, 10, 1 / 6)
        self.assertLess(p_val, 1e-7)
        self.assertAlmostEqual(binomial_upper_tail_pvalue(0, 10, 1 / 6), 1.0)

    def test_evaluate_predictions_order_invariant(self) -> None:
        samples = [
            DiceVideoSample("a", "a.mp4", 1, (4,), 4),
            DiceVideoSample("b", "b.mp4", 3, (1, 4, 6), 11),
        ]
        preds = [
            PredictionRecord("a", "mock-omni", 1, [4], 4, True, "{}"),
            PredictionRecord("b", "mock-omni", 3, [6, 1, 4], 11, True, "{}"),
        ]
        report = evaluate_predictions(samples, preds)
        self.assertEqual(report["overall"]["exact_match"], 1.0)
        self.assertEqual(report["overall"]["sum_accuracy"], 1.0)
        self.assertEqual(report["overall"]["mae"], 0.0)

    def test_end_to_end_cli_mock_eval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            video_file = tmp_path / "clip.mp4"
            video_file.write_bytes(b"\x00\x00\x00\x18ftypmp42")
            manifest = tmp_path / "manifest.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "id": "demo_1",
                        "video_path": "clip.mp4",
                        "num_dice": 1,
                        "ground_truth_faces": [3],
                        "ground_truth_total": 3,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out_dir = tmp_path / "out"
            rc = runner_main(
                [
                    "eval",
                    "--model",
                    "mock-omni",
                    "--manifest",
                    str(manifest),
                    "--output",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "predictions.jsonl").is_file())
            self.assertTrue((out_dir / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
