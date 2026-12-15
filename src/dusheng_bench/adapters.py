"""Omni model adapters for native video + audio inference."""

from __future__ import annotations

from abc import ABC, abstractmethod
import base64
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

from .prompts import SYSTEM_PROMPT, build_user_prompt, parse_model_response
from .schema import DiceVideoSample, OmniModelSpec, PredictionRecord


def guess_video_mime_type(video_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(video_path))
    if mime_type and mime_type.startswith("video/"):
        return mime_type
    ext_map = {
        ".mp4": "video/mp4",
        ".mov": "video/quicktime",
        ".webm": "video/webm",
        ".mkv": "video/x-matroska",
        ".avi": "video/x-msvideo",
    }
    return ext_map.get(video_path.suffix.lower(), "video/mp4")


class BaseOmniAdapter(ABC):
    """Base interface for native Omni model adapters."""

    def __init__(
        self,
        spec: OmniModelSpec,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_sec: float = 180.0,
    ) -> None:
        spec.validate_omni()
        self.spec = spec
        self.api_key = api_key if api_key is not None else (
            os.environ.get(spec.api_key_env, "") if spec.api_key_env else ""
        )
        self.base_url = (base_url or spec.base_url).rstrip("/")
        self.timeout_sec = timeout_sec

    @abstractmethod
    def _call_model(self, sample: DiceVideoSample, video_path: Path, prompt: str) -> str:
        """Send video + prompt to the Omni model and return raw text response."""

    def predict(
        self,
        sample: DiceVideoSample,
        video_path: Path,
        allow_missing_video: bool = False,
    ) -> PredictionRecord:
        if not allow_missing_video and not video_path.is_file():
            return PredictionRecord(
                sample_id=sample.id,
                model_key=self.spec.key,
                num_dice=sample.num_dice,
                predicted_faces=None,
                predicted_total=None,
                valid=False,
                raw_response="",
                error=f"Video file not found: {video_path}",
            )

        prompt = build_user_prompt(sample)
        started = time.perf_counter()
        try:
            raw_response = self._call_model(sample, video_path, prompt)
            latency = time.perf_counter() - started
            parsed = parse_model_response(raw_response, sample.num_dice)
            return PredictionRecord(
                sample_id=sample.id,
                model_key=self.spec.key,
                num_dice=sample.num_dice,
                predicted_faces=parsed.faces,
                predicted_total=parsed.total,
                valid=parsed.valid,
                raw_response=raw_response,
                confidence=parsed.confidence,
                reasoning=parsed.reasoning,
                latency_sec=round(latency, 4),
                error=parsed.error,
                metadata={"provider": self.spec.provider, "model_id": self.spec.model_id},
            )
        except Exception as exc:  # noqa: BLE001
            latency = time.perf_counter() - started
            return PredictionRecord(
                sample_id=sample.id,
                model_key=self.spec.key,
                num_dice=sample.num_dice,
                predicted_faces=None,
                predicted_total=None,
                valid=False,
                raw_response="",
                latency_sec=round(latency, 4),
                error=f"{type(exc).__name__}: {exc}",
                metadata={"provider": self.spec.provider, "model_id": self.spec.model_id},
            )


class MockOmniAdapter(BaseOmniAdapter):
    """Deterministic local Omni stub for dry-runs and automated tests."""

    def _call_model(self, sample: DiceVideoSample, video_path: Path, prompt: str) -> str:
        digest = hashlib.sha256(f"{self.spec.key}:{sample.id}:{sample.num_dice}".encode("utf-8")).digest()
        faces = sorted((digest[i % len(digest)] % 6) + 1 for i in range(sample.num_dice))
        payload = {
            "faces": faces,
            "total": sum(faces),
            "confidence": 0.25,
            "reasoning": "Mock Omni dry-run prediction derived deterministically from sample id.",
        }
        return json.dumps(payload, ensure_ascii=False)


class GeminiOmniAdapter(BaseOmniAdapter):
    """Adapter for Google Gemini native Omni API (video + audio inline data)."""

    def _call_model(self, sample: DiceVideoSample, video_path: Path, prompt: str) -> str:
        if not self.api_key:
            raise RuntimeError(
                f"Missing API key for '{self.spec.key}'. Set environment variable '{self.spec.api_key_env}'."
            )

        video_b64 = base64.b64encode(video_path.read_bytes()).decode("ascii")
        mime_type = guess_video_mime_type(video_path)

        url = f"{self.base_url}/models/{self.spec.model_id}:generateContent?key={self.api_key}"
        body = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"inline_data": {"mime_type": mime_type, "data": video_b64}},
                        {"text": prompt},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Gemini API HTTP {exc.code}: {detail}") from exc

        candidates = resp_data.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Gemini API returned no candidates: {resp_data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        text_chunks = [part.get("text", "") for part in parts if isinstance(part, dict)]
        return "".join(text_chunks).strip()


class OpenAICompatibleOmniAdapter(BaseOmniAdapter):
    """Adapter for OpenAI-compatible Omni endpoints (DashScope Qwen-Omni, local vLLM, etc.)."""

    def _call_model(self, sample: DiceVideoSample, video_path: Path, prompt: str) -> str:
        video_b64 = base64.b64encode(video_path.read_bytes()).decode("ascii")
        mime_type = guess_video_mime_type(video_path)
        data_uri = f"data:{mime_type};base64,{video_b64}"

        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        body = {
            "model": self.spec.model_id,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "video_url", "video_url": {"url": data_uri}},
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"OpenAI-compatible Omni API HTTP {exc.code}: {detail}") from exc

        choices = resp_data.get("choices", [])
        if not choices:
            raise RuntimeError(f"API returned no choices: {resp_data}")
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if isinstance(content, list):
            return "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            ).strip()
        return str(content).strip()


def build_adapter(
    spec: OmniModelSpec,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout_sec: float = 180.0,
) -> BaseOmniAdapter:
    """Instantiate the appropriate Omni adapter for a validated OmniModelSpec."""
    spec.validate_omni()
    if spec.provider == "mock":
        return MockOmniAdapter(spec, api_key=api_key, base_url=base_url, timeout_sec=timeout_sec)
    if spec.provider == "gemini":
        return GeminiOmniAdapter(spec, api_key=api_key, base_url=base_url, timeout_sec=timeout_sec)
    if spec.provider == "openai_compatible":
        return OpenAICompatibleOmniAdapter(spec, api_key=api_key, base_url=base_url, timeout_sec=timeout_sec)
    raise ValueError(f"Unsupported Omni adapter provider: '{spec.provider}'")
