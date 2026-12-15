"""Omni-model registry enforcing the Omni-only benchmark policy."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .schema import NonOmniModelError, OmniModelSpec


def default_registry_path() -> Path:
    """Return the default path to configs/omni_models.json."""
    return Path(__file__).resolve().parents[2] / "configs" / "omni_models.json"


class OmniModelRegistry:
    """Registry of approved native Omni models for Dusheng-benchmark."""

    def __init__(self, models: Iterable[OmniModelSpec]) -> None:
        self._models: dict[str, OmniModelSpec] = {}
        for spec in models:
            spec.validate_omni()
            if spec.key in self._models:
                raise ValueError(f"Duplicate model key in registry: '{spec.key}'")
            self._models[spec.key] = spec

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> "OmniModelRegistry":
        config_path = Path(path) if path is not None else default_registry_path()
        with config_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        policy = data.get("policy", {})
        if policy.get("omni_only") is not True:
            raise NonOmniModelError(
                "Registry configuration must declare policy.omni_only = true."
            )

        specs = [OmniModelSpec.from_dict(item) for item in data.get("models", [])]
        return cls(specs)

    def get(self, key: str) -> OmniModelSpec:
        if key not in self._models:
            available = ", ".join(sorted(self._models))
            raise NonOmniModelError(
                f"Model '{key}' is not in the approved Omni model registry. "
                f"Dusheng-benchmark only evaluates registered Omni models. "
                f"Available models: [{available}]"
            )
        return self._models[key]

    def list_models(self) -> list[OmniModelSpec]:
        return [self._models[k] for k in sorted(self._models)]
