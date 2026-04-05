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

import config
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

    def _check_heuristics(
        self, provider: str, path: Path
    ) -> tuple[dict, str] | ProviderFailure:
        """Returns (metadata, body) on success, ProviderFailure on failure."""
        # File exists
        if not path.exists():
            return ProviderFailure(
                provider, "heuristics", f"No output file found for {provider}"
            )
        # Frontmatter parseable
        try:
            post = frontmatter.load(str(path))
        except Exception as exc:
            return ProviderFailure(
                provider, "heuristics",
                f"Malformed frontmatter in {provider} output: {exc}"
            )
        meta = dict(post.metadata)
        body = post.content

        # Schema complete
        for field in REQUIRED_FIELDS:
            if field not in meta or not str(meta[field]).strip():
                return ProviderFailure(
                    provider, "heuristics",
                    f"Missing field '{field}' in {provider} frontmatter"
                )
        # token_count valid
        try:
            if int(meta["token_count"]) <= 0:
                raise ValueError
        except (ValueError, TypeError):
            return ProviderFailure(
                provider, "heuristics",
                f"Invalid token_count in {provider} frontmatter"
            )
        # Content length
        if len(body) < MIN_RESEARCH_CONTENT_LENGTH:
            return ProviderFailure(
                provider, "heuristics",
                f"Response from {provider} too short ({len(body)} chars) — likely incomplete"
            )
        # Refusal detection
        excerpt = body[:300].lower()
        for pattern in REFUSAL_PATTERNS:
            if pattern in excerpt:
                return ProviderFailure(
                    provider, "heuristics",
                    f"Response from {provider} appears to be a refusal or error"
                )
        return meta, body

    def validate(self, stream: str) -> list[ResearchOutput]:
        """
        Validate all 3 provider outputs for a given stream.
        Returns list[ResearchOutput] on success.
        Raises ValidationError with all failures if any phase fails.
        """
        failures: list[ProviderFailure] = []
        parsed: dict[str, tuple[dict, str]] = {}

        for provider in PROVIDERS:
            path = config.RAW_OUTPUT_DIR / stream / f"{provider}.md"
            result = self._check_heuristics(provider, path)
            if isinstance(result, ProviderFailure):
                failures.append(result)
            else:
                parsed[provider] = result

        if failures:
            raise ValidationError(failures)

        query = parsed["openai"][0]["query"]
        relevance_failures = self._check_relevance(query, parsed)
        if relevance_failures:
            raise ValidationError(relevance_failures)

        return [
            ResearchOutput(
                provider=provider,
                content=parsed[provider][1],
                query=parsed[provider][0]["query"],
                stream=parsed[provider][0]["stream"],
                retrieved_at=datetime.fromisoformat(
                    str(parsed[provider][0]["retrieved_at"])
                ),
            )
            for provider in PROVIDERS
        ]

    def _check_relevance(
        self, query: str, parsed: dict[str, tuple[dict, str]]
    ) -> list[ProviderFailure]:
        """Single Claude API call to verify all 3 outputs are relevant to the query."""
        excerpts = {
            p: body[:RELEVANCE_CHECK_EXCERPT_LENGTH]
            for p, (_, body) in parsed.items()
        }
        prompt = (
            f'Given the query: "{query}"\n\n'
            "For each source below, answer YES or NO: is this response substantively about the query?\n"
            "If NO, give a one-sentence reason.\n\n"
            "Respond in exactly this format:\n"
            "openai: YES\n"
            "gemini: NO — <one sentence reason>\n"
            "perplexity: YES\n\n"
            f"SOURCE openai: {excerpts['openai']}\n\n"
            f"SOURCE gemini: {excerpts['gemini']}\n\n"
            f"SOURCE perplexity: {excerpts['perplexity']}"
        )
        response = self._client.messages.create(
            model=SYNTHESIS_MODEL,
            max_tokens=256,
            messages=[{"role": "user", "content": prompt}],
        )
        return self._parse_relevance_response(response.content[0].text)

    def _parse_relevance_response(self, text: str) -> list[ProviderFailure]:
        """Parse Claude's relevance verdict. Returns failures (empty if all pass)."""
        failures = []
        for line in text.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            for provider in PROVIDERS:
                if line.lower().startswith(provider + ":"):
                    verdict_part = line[len(provider) + 1:].strip()
                    first_word = verdict_part.split()[0].upper().rstrip(".,)(")
                    if first_word == "NO":
                        parts = verdict_part.split("—", 1)
                        reason = parts[1].strip() if len(parts) > 1 else "Not relevant to query"
                        failures.append(
                            ProviderFailure(provider, "relevance", reason)
                        )
        return failures
