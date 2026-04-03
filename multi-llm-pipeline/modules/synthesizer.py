"""
Module 3 — Synthesis Engine

Receives three ResearchOutput objects (OpenAI, Gemini, Perplexity) and uses
Claude to synthesize them into a single structured .md document.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import anthropic

from config import (
    ANTHROPIC_API_KEY,
    PROMPTS_DIR,
    SYNTHESIS_MODEL,
    MAX_INPUT_TOKENS_PER_SOURCE,
    SYNTHESIS_OUTPUT_DIR,
)
from modules.runner import ResearchOutput

logger = logging.getLogger(__name__)

# 1 token ≈ 4 characters — avoids a token-counting API call
_CHARS_PER_TOKEN = 4
_MAX_CHARS_PER_SOURCE = MAX_INPUT_TOKENS_PER_SOURCE * _CHARS_PER_TOKEN


class SynthesisError(Exception):
    """Raised when the Claude API call fails."""


@dataclass
class SynthesisResult:
    stream: str
    query: str
    document: str        # full .md with 8-section schema
    output_path: Path    # outputs/synthesis/{stream}.md
    model_used: str
    tokens_used: int
    truncated: bool      # True if any input was trimmed


class SynthesisEngine:

    _SOURCE_LABELS: dict[str, str] = {
        "openai": "SOURCE 1: OpenAI o3-deep-research",
        "gemini": "SOURCE 2: Gemini Deep Research",
        "perplexity": "SOURCE 3: Perplexity Sonar Deep Research",
    }

    def __init__(self) -> None:
        self._client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self._system_prompt = (PROMPTS_DIR / "synthesis.txt").read_text(encoding="utf-8")

    def _truncate(self, content: str) -> tuple[str, bool]:
        """Return (content, was_truncated). Truncates to _MAX_CHARS_PER_SOURCE."""
        if len(content) > _MAX_CHARS_PER_SOURCE:
            return content[:_MAX_CHARS_PER_SOURCE], True
        return content, False

    def _build_user_message(
        self, research_outputs: list[ResearchOutput]
    ) -> tuple[str, bool]:
        """Build the formatted user message. Returns (message, any_truncated)."""
        any_truncated = False
        parts: list[str] = []
        for output in research_outputs:
            content, was_truncated = self._truncate(output.content)
            if was_truncated:
                logger.warning(
                    "Input from %s truncated: %d chars → %d chars",
                    output.provider,
                    len(output.content),
                    _MAX_CHARS_PER_SOURCE,
                )
                any_truncated = True
            label = self._SOURCE_LABELS.get(
                output.provider, f"SOURCE: {output.provider}"
            )
            parts.append(f"## {label}\n{content}")
        return "\n\n".join(parts), any_truncated

    def run(self, research_outputs: list[ResearchOutput]) -> SynthesisResult:
        if not any(r.content.strip() for r in research_outputs):
            raise ValueError("All research outputs are empty — nothing to synthesize.")

        if len(research_outputs) != 3:
            raise ValueError(
                f"Expected exactly 3 research outputs, got {len(research_outputs)}."
            )

        queries = {r.query for r in research_outputs}
        if len(queries) > 1:
            raise ValueError(
                f"All research outputs must share the same query. Got: {queries}"
            )

        streams = {r.stream for r in research_outputs}
        if len(streams) > 1:
            raise ValueError(
                f"All research outputs must share the same stream. Got: {streams}"
            )

        user_message, truncated = self._build_user_message(research_outputs)
        query = research_outputs[0].query
        stream = research_outputs[0].stream

        try:
            response = self._client.messages.create(
                model=SYNTHESIS_MODEL,
                max_tokens=8192,
                system=self._system_prompt,
                messages=[{"role": "user", "content": user_message}],
            )
        except anthropic.APIError as exc:
            raise SynthesisError(f"Claude API call failed: {exc}") from exc

        document = response.content[0].text
        tokens_used = response.usage.input_tokens + response.usage.output_tokens

        SYNTHESIS_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output_path = SYNTHESIS_OUTPUT_DIR / f"{stream}.md"
        output_path.write_text(document, encoding="utf-8")

        return SynthesisResult(
            stream=stream,
            query=query,
            document=document,
            output_path=output_path,
            model_used=SYNTHESIS_MODEL,
            tokens_used=tokens_used,
            truncated=truncated,
        )
