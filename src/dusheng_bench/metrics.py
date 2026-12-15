"""Scoring metrics and exact statistical tests vs. blind chance."""

from __future__ import annotations

import math
from typing import Any

from .schema import DiceVideoSample, PredictionRecord


def max_blind_exact_match_prob(num_dice: int) -> float:
    """Maximum exact-match probability achievable by a blind predictor for k fair 6-sided dice.

    For k=1: 1/6 (~0.1667)
    For k=2: 2/36 (~0.0556, e.g. always guessing {1, 2})
    For k=3: 6/216 (~0.0278, e.g. always guessing {1, 2, 3})
    For general k: distributing counts as evenly as possible across 6 faces maximizes k! / (6^k * prod(c_i!)).
    """
    if num_dice < 1:
        raise ValueError("num_dice must be >= 1")
    q, r = divmod(num_dice, 6)
    denom_fact = (math.factorial(q + 1) ** r) * (math.factorial(q) ** (6 - r))
    return math.factorial(num_dice) / ((6**num_dice) * denom_fact)


def binomial_upper_tail_pvalue(successes: int, trials: int, p0: float) -> float:
    """One-sided exact binomial test P(X >= successes) under X ~ Binomial(trials, p0)."""
    if trials <= 0:
        return 1.0
    if successes <= 0:
        return 1.0
    if successes > trials:
        return 0.0
    p0 = max(0.0, min(1.0, p0))
    total = 0.0
    for k in range(successes, trials + 1):
        total += math.comb(trials, k) * (p0**k) * ((1.0 - p0) ** (trials - k))
    return min(1.0, max(0.0, total))


def _score_subset(
    samples: list[DiceVideoSample],
    pred_map: dict[str, PredictionRecord],
) -> dict[str, Any]:
    total = len(samples)
    valid_count = 0
    exact_matches = 0
    sum_matches = 0
    abs_errors: list[int] = []
    latencies: list[float] = []
    chance_probs: list[float] = []

    for sample in samples:
        chance_probs.append(max_blind_exact_match_prob(sample.num_dice))
        rec = pred_map.get(sample.id)
        if rec is None:
            continue
        if rec.latency_sec > 0:
            latencies.append(rec.latency_sec)
        if not rec.valid or rec.predicted_faces is None or rec.predicted_total is None:
            continue

        valid_count += 1
        if sorted(rec.predicted_faces) == sorted(sample.ground_truth_faces):
            exact_matches += 1
        if rec.predicted_total == sample.ground_truth_total:
            sum_matches += 1
        abs_errors.append(abs(rec.predicted_total - sample.ground_truth_total))

    avg_chance = sum(chance_probs) / total if total else 0.0
    p_vs_chance = binomial_upper_tail_pvalue(exact_matches, total, avg_chance)

    return {
        "total_samples": total,
        "valid_predictions": valid_count,
        "valid_rate": round(valid_count / total, 6) if total else 0.0,
        "exact_match_count": exact_matches,
        "exact_match": round(exact_matches / total, 6) if total else 0.0,
        "sum_match_count": sum_matches,
        "sum_accuracy": round(sum_matches / total, 6) if total else 0.0,
        "mae": round(sum(abs_errors) / len(abs_errors), 6) if abs_errors else None,
        "chance_exact_match": round(avg_chance, 6),
        "p_vs_chance": round(p_vs_chance, 6),
        "avg_latency_sec": round(sum(latencies) / len(latencies), 4) if latencies else 0.0,
    }


def evaluate_predictions(
    samples: list[DiceVideoSample],
    predictions: list[PredictionRecord],
    model_key: str | None = None,
) -> dict[str, Any]:
    """Compute overall and per-num_dice metrics for predictions against ground truth."""
    pred_map = {rec.sample_id: rec for rec in predictions}
    inferred_model = model_key or (predictions[0].model_key if predictions else "unknown")

    overall = _score_subset(samples, pred_map)
    by_num_dice: dict[str, dict[str, Any]] = {}
    for k in sorted({s.num_dice for s in samples}):
        subset = [s for s in samples if s.num_dice == k]
        by_num_dice[str(k)] = _score_subset(subset, pred_map)

    return {
        "benchmark": "Dusheng-benchmark",
        "policy": "omni_only",
        "model_key": inferred_model,
        "overall": overall,
        "by_num_dice": by_num_dice,
    }


def format_markdown_row(report: dict[str, Any]) -> str:
    """Format a report summary as a Markdown leaderboard table row."""
    ov = report["overall"]
    mae_str = f"{ov['mae']:.3f}" if ov["mae"] is not None else "N/A"
    return (
        f"| - | `{report['model_key']}` | {ov['total_samples']} | "
        f"{ov['exact_match'] * 100:.2f}% | {ov['sum_accuracy'] * 100:.2f}% | "
        f"{mae_str} | {ov['valid_rate'] * 100:.1f}% | {ov['p_vs_chance']:.4f} |"
    )
