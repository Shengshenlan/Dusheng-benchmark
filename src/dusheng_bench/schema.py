"""Data schemas and strict validation for Dusheng-benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

REQUIRED_OMNI_MODALITIES = frozenset({"video", "audio"})
SUPPORTED_VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".webm", ".mkv", ".avi"})


class BenchmarkValidationError(ValueError):
    """Raised when dataset samples or configuration violate benchmark rules."""


class NonOmniModelError(ValueError):
    """Raised when a non-Omni model is submitted to Dusheng-benchmark."""


@dataclass(frozen=True)
class OmniModelSpec:
    """Specification for an eligible native Omni model."""

    key: str
    display_name: str
    provider: str
    model_id: str
    is_omni: bool
    modalities: tuple[str, ...]
    api_key_env: str = ""
    base_url: str = ""
    notes: str = ""

    def validate_omni(self) -> None:
        """Enforce the strict Omni-only policy (native video + audio)."""
        if not self.is_omni:
            raise NonOmniModelError(
                f"Model '{self.key}' is not marked as an Omni model (is_omni=False). "
                "Dusheng-benchmark only evaluates native Omni models."
            )
        modality_set = {m.strip().lower() for m in self.modalities}
        missing = REQUIRED_OMNI_MODALITIES - modality_set
        if missing:
            missing_str = ", ".join(sorted(missing))
            raise NonOmniModelError(
                f"Model '{self.key}' is missing required Omni modalities: {missing_str}. "
                "Only models natively supporting both video and audio are eligible."
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OmniModelSpec":
        spec = cls(
            key=str(data["key"]).strip(),
            display_name=str(data.get("display_name", data["key"])).strip(),
            provider=str(data["provider"]).strip().lower(),
            model_id=str(data["model_id"]).strip(),
            is_omni=bool(data.get("is_omni", False)),
            modalities=tuple(str(m).strip().lower() for m in data.get("modalities", [])),
            api_key_env=str(data.get("api_key_env", "")).strip(),
            base_url=str(data.get("base_url", "")).strip(),
            notes=str(data.get("notes", "")).strip(),
        )
        spec.validate_omni()
        return spec


@dataclass(frozen=True)
class DiceVideoSample:
    """One video clip sample in the Dusheng-benchmark manifest."""

    id: str
    video_path: str
    num_dice: int
    ground_truth_faces: tuple[int, ...]
    ground_truth_total: int
    has_audio: bool = True
    cut_before_reveal: bool = True
    cut_timestamp_sec: float | None = None
    scene: str = ""
    difficulty: str = ""
    notes: str = ""

    def resolve_video_path(self, manifest_path: Path) -> Path:
        raw = Path(self.video_path)
        if raw.is_absolute():
            return raw
        return (manifest_path.parent / raw).resolve()

    def validate(self, manifest_path: Path | None = None, check_files: bool = False) -> None:
        if not self.id:
            raise BenchmarkValidationError("Sample 'id' must be non-empty.")
        if self.num_dice < 1:
            raise BenchmarkValidationError(f"Sample '{self.id}': num_dice must be >= 1.")
        if len(self.ground_truth_faces) != self.num_dice:
            raise BenchmarkValidationError(
                f"Sample '{self.id}': expected {self.num_dice} faces, got {len(self.ground_truth_faces)}."
            )
        for face in self.ground_truth_faces:
            if not isinstance(face, int) or face < 1 or face > 6:
                raise BenchmarkValidationError(
                    f"Sample '{self.id}': invalid die face '{face}' (must be integer 1..6)."
                )
        expected_total = sum(self.ground_truth_faces)
        if self.ground_truth_total != expected_total:
            raise BenchmarkValidationError(
                f"Sample '{self.id}': ground_truth_total ({self.ground_truth_total}) "
                f"!= sum(ground_truth_faces) ({expected_total})."
            )
        if not self.video_path:
            raise BenchmarkValidationError(f"Sample '{self.id}': video_path must be non-empty.")

        suffix = Path(self.video_path).suffix.lower()
        if suffix and suffix not in SUPPORTED_VIDEO_EXTENSIONS:
            raise BenchmarkValidationError(
                f"Sample '{self.id}': unsupported video extension '{suffix}'. "
                f"Supported: {sorted(SUPPORTED_VIDEO_EXTENSIONS)}"
            )

        if check_files and manifest_path is not None:
            resolved = self.resolve_video_path(manifest_path)
            if not resolved.is_file():
                raise BenchmarkValidationError(
                    f"Sample '{self.id}': video file not found at '{resolved}'."
                )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiceVideoSample":
        faces_raw = data.get("ground_truth_faces")
        if not isinstance(faces_raw, list):
            raise BenchmarkValidationError(
                f"Sample '{data.get('id', '?')}': ground_truth_faces must be a list of ints."
            )
        faces = tuple(int(x) for x in faces_raw)
        num_dice = int(data.get("num_dice", len(faces)))
        total = int(data.get("ground_truth_total", sum(faces)))
        cut_ts = data.get("cut_timestamp_sec")
        return cls(
            id=str(data.get("id", "")).strip(),
            video_path=str(data.get("video_path", "")).strip(),
            num_dice=num_dice,
            ground_truth_faces=faces,
            ground_truth_total=total,
            has_audio=bool(data.get("has_audio", True)),
            cut_before_reveal=bool(data.get("cut_before_reveal", True)),
            cut_timestamp_sec=float(cut_ts) if cut_ts is not None else None,
            scene=str(data.get("scene", "")),
            difficulty=str(data.get("difficulty", "")),
            notes=str(data.get("notes", "")),
        )


@dataclass
class PredictionRecord:
    """Per-sample prediction record saved to JSONL."""

    sample_id: str
    model_key: str
    num_dice: int
    predicted_faces: list[int] | None
    predicted_total: int | None
    valid: bool
    raw_response: str
    confidence: float | None = None
    reasoning: str = ""
    latency_sec: float = 0.0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PredictionRecord":
        return cls(
            sample_id=str(data["sample_id"]),
            model_key=str(data.get("model_key", "")),
            num_dice=int(data["num_dice"]),
            predicted_faces=list(data["predicted_faces"]) if data.get("predicted_faces") is not None else None,
            predicted_total=int(data["predicted_total"]) if data.get("predicted_total") is not None else None,
            valid=bool(data.get("valid", False)),
            raw_response=str(data.get("raw_response", "")),
            confidence=float(data["confidence"]) if data.get("confidence") is not None else None,
            reasoning=str(data.get("reasoning", "")),
            latency_sec=float(data.get("latency_sec", 0.0)),
            error=str(data["error"]) if data.get("error") is not None else None,
            metadata=dict(data.get("metadata", {})),
        )


def load_manifest(manifest_path: str | Path, check_files: bool = False) -> list[DiceVideoSample]:
    """Load and validate a JSONL dataset manifest."""
    path = Path(manifest_path).resolve()
    if not path.is_file():
        raise BenchmarkValidationError(f"Manifest file does not exist: {path}")

    samples: list[DiceVideoSample] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise BenchmarkValidationError(
                    f"Manifest line {line_no}: invalid JSON ({exc})."
                ) from exc
            sample = DiceVideoSample.from_dict(payload)
            sample.validate(manifest_path=path, check_files=check_files)
            if sample.id in seen_ids:
                raise BenchmarkValidationError(
                    f"Manifest line {line_no}: duplicate sample id '{sample.id}'."
                )
            seen_ids.add(sample.id)
            samples.append(sample)

    if not samples:
        raise BenchmarkValidationError(f"Manifest '{path}' contains no samples.")
    return samples
