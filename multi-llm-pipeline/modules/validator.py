"""
Module 2 — Input Validator

Validates and normalizes all inputs before they enter the pipeline.
No API calls. Pure logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import SUPPORTED_MODELS, DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class PipelineInput:
    """Validated, normalized input ready for the pipeline."""
    query: str
    models: list[str]
    stream: str                        # filesystem-safe label for this run
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    output_dir: Path = field(default_factory=lambda: Path("outputs"))
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationResult:
    ok: bool
    input: PipelineInput | None = None
    errors: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return self.ok


# ---------------------------------------------------------------------------
# Validator
# ---------------------------------------------------------------------------

class InputValidator:
    """
    Validates raw user-supplied input dicts and returns a ValidationResult.

    Expected raw input keys
    -----------------------
    query       : str   — the research question / prompt
    models      : list  — one or more model identifiers
    stream      : str   — label for this run (used as a directory name)
    max_tokens  : int   — optional, defaults to config.DEFAULT_MAX_TOKENS
    temperature : float — optional, defaults to config.DEFAULT_TEMPERATURE
    output_dir  : str   — optional path, defaults to "outputs"
    """

    MAX_QUERY_LEN = 8_000
    MIN_QUERY_LEN = 10
    MAX_MODELS = 10

    def validate(self, raw: dict[str, Any]) -> ValidationResult:
        errors: list[str] = []

        query = self._validate_query(raw.get("query"), errors)
        models = self._validate_models(raw.get("models"), errors)
        stream = self._validate_stream(raw.get("stream"), errors)
        max_tokens = self._validate_max_tokens(raw.get("max_tokens"), errors)
        temperature = self._validate_temperature(raw.get("temperature"), errors)
        output_dir = self._validate_output_dir(raw.get("output_dir"), errors)

        if errors:
            return ValidationResult(ok=False, errors=errors)

        return ValidationResult(
            ok=True,
            input=PipelineInput(
                query=query,
                models=models,
                stream=stream,
                max_tokens=max_tokens,
                temperature=temperature,
                output_dir=output_dir,
                extra={
                    k: v for k, v in raw.items()
                    if k not in {"query", "models", "stream", "max_tokens",
                                 "temperature", "output_dir"}
                },
            ),
        )

    # ------------------------------------------------------------------
    # Field validators — each appends to `errors` and returns a value
    # (may be None / sentinel when invalid; caller checks `errors` list)
    # ------------------------------------------------------------------

    def _validate_query(self, value: Any, errors: list[str]) -> str:
        if not isinstance(value, str) or not value.strip():
            errors.append("'query' must be a non-empty string.")
            return ""
        q = value.strip()
        if len(q) < self.MIN_QUERY_LEN:
            errors.append(
                f"'query' is too short (min {self.MIN_QUERY_LEN} chars)."
            )
        if len(q) > self.MAX_QUERY_LEN:
            errors.append(
                f"'query' exceeds max length ({self.MAX_QUERY_LEN} chars)."
            )
        return q

    def _validate_models(self, value: Any, errors: list[str]) -> list[str]:
        if value is None:
            errors.append("'models' is required.")
            return []
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list) or len(value) == 0:
            errors.append("'models' must be a non-empty list of model names.")
            return []
        if len(value) > self.MAX_MODELS:
            errors.append(
                f"'models' exceeds the maximum of {self.MAX_MODELS} models."
            )
        cleaned: list[str] = []
        for m in value:
            if not isinstance(m, str) or not m.strip():
                errors.append(f"Invalid model entry: {m!r}")
                continue
            m = m.strip()
            if m not in SUPPORTED_MODELS:
                errors.append(
                    f"Unsupported model: '{m}'. "
                    f"Supported: {sorted(SUPPORTED_MODELS)}"
                )
            else:
                cleaned.append(m)
        return cleaned

    def _validate_stream(self, value: Any, errors: list[str]) -> str:
        if not isinstance(value, str) or not value.strip():
            errors.append("'stream' must be a non-empty string.")
            return ""
        s = value.strip()
        # Allow alphanumeric, hyphens, underscores — safe for directory names
        safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in s)
        if safe != s:
            # Silently normalize rather than reject
            pass
        return safe

    def _validate_max_tokens(self, value: Any, errors: list[str]) -> int:
        if value is None:
            return DEFAULT_MAX_TOKENS
        if not isinstance(value, int) or isinstance(value, bool):
            errors.append("'max_tokens' must be an integer.")
            return DEFAULT_MAX_TOKENS
        if value < 1 or value > 200_000:
            errors.append("'max_tokens' must be between 1 and 200,000.")
        return value

    def _validate_temperature(self, value: Any, errors: list[str]) -> float:
        if value is None:
            return DEFAULT_TEMPERATURE
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            errors.append("'temperature' must be a number.")
            return DEFAULT_TEMPERATURE
        f = float(value)
        if not (0.0 <= f <= 2.0):
            errors.append("'temperature' must be between 0.0 and 2.0.")
        return f

    def _validate_output_dir(self, value: Any, errors: list[str]) -> Path:
        if value is None:
            return Path("outputs")
        if not isinstance(value, (str, Path)):
            errors.append("'output_dir' must be a path string.")
            return Path("outputs")
        return Path(value)
