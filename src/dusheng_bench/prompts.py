"""Standardized prompts and robust prediction parsing for dice pip prediction."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re

from .schema import DiceVideoSample

SYSTEM_PROMPT = (
    "You are an expert Omni multimodal model evaluated on Dusheng-benchmark "
    "(video-based dice pip prediction). Carefully analyze BOTH the visual motion "
    "and the audio track of the video (dice impacts, rolls, bounces, and shaking rhythm) "
    "to predict the final resting face values of the standard 6-sided dice (1 to 6). "
    "Always reply with a valid JSON object and no extra markdown commentary."
)


def build_user_prompt(sample: DiceVideoSample) -> str:
    """Build the standardized user prompt for a single or multi-die video sample."""
    if sample.num_dice == 1:
        task_desc = (
            "Watch and listen carefully to this video of 1 standard 6-sided die (values 1 to 6). "
            "Predict the final resting pip value of the die."
        )
        example = '{"faces": [4], "total": 4, "confidence": 0.65, "reasoning": "brief audio-visual cue"}'
    else:
        task_desc = (
            f"Watch and listen carefully to this video involving {sample.num_dice} standard 6-sided dice "
            f"(each value 1 to 6). Predict the final resting pip values of all {sample.num_dice} dice "
            "and their sum."
        )
        example_faces = ", ".join(str((i % 6) + 1) for i in range(sample.num_dice))
        example_total = sum((i % 6) + 1 for i in range(sample.num_dice))
        example = (
            f'{{"faces": [{example_faces}], "total": {example_total}, '
            '"confidence": 0.50, "reasoning": "brief audio-visual cue"}'
        )

    return (
        f"{task_desc}\n"
        "Respond strictly in JSON with the following keys:\n"
        f'- "faces": array of exactly {sample.num_dice} integer(s), each between 1 and 6\n'
        '- "total": integer sum of "faces"\n'
        '- "confidence": float between 0.0 and 1.0\n'
        '- "reasoning": concise explanation of the visual and acoustic cues used\n'
        f"Example format: {example}"
    )


@dataclass(frozen=True)
class ParsedPrediction:
    faces: list[int] | None
    total: int | None
    valid: bool
    confidence: float | None = None
    reasoning: str = ""
    error: str | None = None


def _extract_json_block(text: str) -> dict | None:
    stripped = text.strip()
    if not stripped:
        return None

    # Direct JSON parse
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fenced ```json ... ``` block
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    # First {...} object fallback
    brace_match = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
    if brace_match:
        try:
            parsed = json.loads(brace_match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

    return None


def _validate_faces(faces: list[int], num_dice: int) -> bool:
    return (
        len(faces) == num_dice
        and all(isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 6 for v in faces)
    )


def parse_model_response(raw_text: str, num_dice: int) -> ParsedPrediction:
    """Parse an Omni model's text response into validated dice faces & total."""
    data = _extract_json_block(raw_text)
    if data is not None:
        raw_faces = data.get("faces")
        raw_total = data.get("total")
        confidence = data.get("confidence")
        reasoning = str(data.get("reasoning", "")).strip()

        parsed_conf: float | None = None
        if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
            parsed_conf = max(0.0, min(1.0, float(confidence)))

        # Accept scalar "face" / "prediction" / "total" for single-die responses
        if raw_faces is None and num_dice == 1:
            scalar = data.get("face", data.get("prediction", raw_total))
            if isinstance(scalar, int) and not isinstance(scalar, bool):
                raw_faces = [scalar]

        if isinstance(raw_faces, list):
            try:
                faces = [int(v) if not isinstance(v, bool) else -1 for v in raw_faces]
            except (TypeError, ValueError):
                faces = []
            if _validate_faces(faces, num_dice):
                computed_total = sum(faces)
                return ParsedPrediction(
                    faces=sorted(faces),
                    total=computed_total,
                    valid=True,
                    confidence=parsed_conf,
                    reasoning=reasoning,
                )

        return ParsedPrediction(
            faces=None,
            total=None,
            valid=False,
            confidence=parsed_conf,
            reasoning=reasoning,
            error=f"Invalid faces in JSON response for num_dice={num_dice}.",
        )

    # Fallback: for single die, allow a clean standalone digit 1..6
    if num_dice == 1:
        digits = re.findall(r"\b([1-6])\b", raw_text)
        if len(digits) == 1:
            val = int(digits[0])
            return ParsedPrediction(
                faces=[val],
                total=val,
                valid=True,
                reasoning="Extracted single pip value from plain-text fallback.",
            )

    return ParsedPrediction(
        faces=None,
        total=None,
        valid=False,
        error="Could not parse valid dice prediction from response.",
    )
