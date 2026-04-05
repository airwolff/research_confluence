"""
Module 2 — Research Output Validator

Reads raw Markdown files (with YAML frontmatter) from outputs/raw/{stream}/,
validates them in two phases, and returns clean ResearchOutput objects
for Module 3 (Synthesis Engine).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import anthropic
import frontmatter

from config import (
    ANTHROPIC_API_KEY,
    MIN_RESEARCH_CONTENT_LENGTH,
    RELEVANCE_CHECK_EXCERPT_LENGTH,
    RAW_OUTPUT_DIR,
    SYNTHESIS_MODEL,
)
from modules.runner import ResearchOutput

logger = logging.getLogger(__name__)

PROVIDERS = ("openai", "gemini", "perplexity")

REQUIRED_FIELDS = ("provider", "query", "stream", "retrieved_at", "model", "token_count")

REFUSAL_PATTERNS = (
    "i cannot",
    "i'm unable",
    "i am unable",
    "error:",
    "i don't have access",
    "as an ai",
)


@dataclass
class ProviderFailure:
    provider: str  # "openai" | "gemini" | "perplexity"
    phase: str     # "heuristics" | "relevance"
    reason: str


class ValidationError(Exception):
    """Raised when one or more research outputs fail validation."""

    def __init__(self, failures: list[ProviderFailure]) -> None:
        self.failures = failures
        lines = [f"[{f.phase}] {f.provider}: {f.reason}" for f in failures]
        super().__init__("Validation failed:\n" + "\n".join(lines))


class OutputValidator:

    def __init__(self) -> None:
        self._client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    def validate(self, stream: str) -> list[ResearchOutput]:
        raise NotImplementedError
