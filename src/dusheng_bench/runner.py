"""CLI runner for Dusheng-benchmark (Omni-only video dice prediction)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .adapters import build_adapter
from .metrics import evaluate_predictions, format_markdown_row
from .registry import OmniModelRegistry
from .schema import PredictionRecord, load_manifest


def _load_predictions_jsonl(path: Path) -> list[PredictionRecord]:
    records: list[PredictionRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            records.append(PredictionRecord.from_dict(json.loads(line)))
    return records


def cmd_list_models(args: argparse.Namespace) -> int:
    registry = OmniModelRegistry.from_file(args.registry)
    models = registry.list_models()
    print(f"Registered Omni Models ({len(models)}) — Omni-Only Policy Enforced:\n")
    for spec in models:
        mods = ",".join(spec.modalities)
        print(f"- {spec.key:18s} | {spec.display_name:26s} | provider={spec.provider:17s} | modalities={mods}")
    return 0


def cmd_validate_dataset(args: argparse.Namespace) -> int:
    samples = load_manifest(args.manifest, check_files=args.check_files)
    num_dice_counts: dict[int, int] = {}
    audio_count = 0
    for sample in samples:
        num_dice_counts[sample.num_dice] = num_dice_counts.get(sample.num_dice, 0) + 1
        if sample.has_audio:
            audio_count += 1
    print(f"Manifest valid: {len(samples)} sample(s) loaded from {Path(args.manifest).resolve()}")
    print(f"Dice count breakdown: {dict(sorted(num_dice_counts.items()))}")
    print(f"Samples with audio: {audio_count}/{len(samples)}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    registry = OmniModelRegistry.from_file(args.registry)
    spec = registry.get(args.model)  # Enforces Omni-only policy
    manifest_path = Path(args.manifest).resolve()
    samples = load_manifest(manifest_path, check_files=not args.allow_missing_videos)
    if args.limit is not None and args.limit > 0:
        samples = samples[: args.limit]

    adapter = build_adapter(
        spec,
        api_key=args.api_key,
        base_url=args.base_url,
        timeout_sec=args.timeout,
    )

    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "predictions.jsonl"
    summary_path = out_dir / "summary.json"

    predictions: list[PredictionRecord] = []
    with preds_path.open("w", encoding="utf-8") as fh:
        for idx, sample in enumerate(samples, start=1):
            video_path = sample.resolve_video_path(manifest_path)
            rec = adapter.predict(
                sample,
                video_path,
                allow_missing_video=args.allow_missing_videos,
            )
            predictions.append(rec)
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()
            status = f"pred={rec.predicted_faces}" if rec.valid else f"INVALID ({rec.error})"
            print(f"[{idx}/{len(samples)}] {sample.id} | gt={list(sample.ground_truth_faces)} | {status}")

    report = evaluate_predictions(samples, predictions, model_key=spec.key)
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Dusheng-benchmark Summary ===")
    print(json.dumps(report["overall"], indent=2, ensure_ascii=False))
    print("\nLeaderboard Markdown Row:")
    print(format_markdown_row(report))
    print(f"\nSaved predictions to: {preds_path}")
    print(f"Saved summary to:     {summary_path}")
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    samples = load_manifest(args.manifest, check_files=False)
    predictions = _load_predictions_jsonl(Path(args.predictions).resolve())
    report = evaluate_predictions(samples, predictions, model_key=args.model)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("\nLeaderboard Markdown Row:")
    print(format_markdown_row(report))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dusheng-bench",
        description="Dusheng-benchmark: Video-based dice pip prediction benchmark (Omni models only).",
    )
    parser.add_argument(
        "--registry",
        default=None,
        help="Optional path to custom omni_models.json registry.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-models", help="List approved Omni models.")
    p_list.set_defaults(func=cmd_list_models)

    p_val = sub.add_parser("validate-dataset", help="Validate a dataset manifest JSONL.")
    p_val.add_argument("--manifest", required=True, help="Path to dataset manifest JSONL.")
    p_val.add_argument(
        "--check-files",
        action="store_true",
        help="Verify that every referenced video file exists on disk.",
    )
    p_val.set_defaults(func=cmd_validate_dataset)

    p_eval = sub.add_parser("eval", help="Evaluate an approved Omni model on a video manifest.")
    p_eval.add_argument("--model", required=True, help="Registered Omni model key (e.g., gemini-2.5-pro).")
    p_eval.add_argument("--manifest", required=True, help="Path to dataset manifest JSONL.")
    p_eval.add_argument("--output", required=True, help="Output directory for predictions and summary.")
    p_eval.add_argument("--api-key", default=None, help="Optional API key override.")
    p_eval.add_argument("--base-url", default=None, help="Optional API base URL override.")
    p_eval.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout in seconds.")
    p_eval.add_argument("--limit", type=int, default=None, help="Evaluate only the first N samples.")
    p_eval.add_argument(
        "--allow-missing-videos",
        action="store_true",
        help="Allow missing video files (useful only for mock-omni dry-runs).",
    )
    p_eval.set_defaults(func=cmd_eval)

    p_score = sub.add_parser("score", help="Score an existing predictions.jsonl file.")
    p_score.add_argument("--manifest", required=True, help="Path to dataset manifest JSONL.")
    p_score.add_argument("--predictions", required=True, help="Path to predictions.jsonl.")
    p_score.add_argument("--model", default=None, help="Optional model name override.")
    p_score.set_defaults(func=cmd_score)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
