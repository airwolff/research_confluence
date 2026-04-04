# Output Validator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Module 2 — a two-phase research output validator that reads Markdown+frontmatter files from disk, runs heuristic checks on all 3 providers, then calls Claude to verify relevance, returning clean `ResearchOutput` objects for Module 3.

**Architecture:** `OutputValidator.validate(stream)` reads `outputs/raw/{stream}/{provider}.md` for each of the 3 fixed providers. Phase 1 runs all heuristic checks (file existence, frontmatter schema, length, refusal detection) across all 3 providers and collects every failure before raising. Phase 2 makes a single Claude API call to verify relevance. Any failure raises `ValidationError` carrying all `ProviderFailure` details.

**Tech Stack:** Python 3.12, `python-frontmatter`, `anthropic` SDK, `pytest`

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `config.py` | Modify | Add `MIN_RESEARCH_CONTENT_LENGTH`, `RELEVANCE_CHECK_EXCERPT_LENGTH`, `RAW_OUTPUT_DIR` |
| `modules/output_validator.py` | Create | `ProviderFailure`, `ValidationError`, `OutputValidator` |
| `tests/test_output_validator.py` | Create | Unit + integration tests |

---

## Task 1: Add config constants and install dependency

**Files:**
- Modify: `config.py`

- [ ] **Step 1: Install python-frontmatter into the venv**

```bash
cd /Users/andywolff/Desktop/projects/research/multi-llm-pipeline
/Users/andywolff/Desktop/projects/research/.venv/bin/pip install python-frontmatter>=1.1.0
```

Expected: `Successfully installed python-frontmatter-...`

- [ ] **Step 2: Append constants to config.py after the Synthesis Engine block**

```python
# Research Output Validator (Module 2)
MIN_RESEARCH_CONTENT_LENGTH = 500       # minimum body chars per provider
RELEVANCE_CHECK_EXCERPT_LENGTH = 1_000  # chars sent to Claude per provider
RAW_OUTPUT_DIR = OUTPUTS_DIR / "raw"
```

- [ ] **Step 3: Verify imports**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/python -c "
from config import MIN_RESEARCH_CONTENT_LENGTH, RELEVANCE_CHECK_EXCERPT_LENGTH, RAW_OUTPUT_DIR
print(MIN_RESEARCH_CONTENT_LENGTH, RELEVANCE_CHECK_EXCERPT_LENGTH, RAW_OUTPUT_DIR)
"
```

Expected: `500 1000 .../outputs/raw`

- [ ] **Step 4: Commit**

```bash
git add config.py
git commit -m "feat: add output validator config constants"
```

---

## Task 2: Data structures — ProviderFailure and ValidationError (TDD)

**Files:**
- Create: `modules/output_validator.py`
- Create: `tests/test_output_validator.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_output_validator.py`:

```python
import pytest
from modules.output_validator import ProviderFailure, ValidationError


def test_provider_failure_fields():
    f = ProviderFailure(provider="openai", phase="heuristics", reason="File missing")
    assert f.provider == "openai"
    assert f.phase == "heuristics"
    assert f.reason == "File missing"


def test_validation_error_message_lists_all_failures():
    failures = [
        ProviderFailure("openai", "heuristics", "File missing"),
        ProviderFailure("gemini", "heuristics", "Content too short"),
    ]
    err = ValidationError(failures)
    msg = str(err)
    assert "[heuristics] openai: File missing" in msg
    assert "[heuristics] gemini: Content too short" in msg


def test_validation_error_stores_failures():
    failures = [ProviderFailure("perplexity", "relevance", "Off topic")]
    err = ValidationError(failures)
    assert len(err.failures) == 1
    assert err.failures[0].provider == "perplexity"
```

- [ ] **Step 2: Run to confirm they fail**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_output_validator.py -v
```

Expected: `ERROR — ModuleNotFoundError: No module named 'modules.output_validator'`

- [ ] **Step 3: Create modules/output_validator.py with data structures**

```python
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
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_output_validator.py -v
```

Expected: 3 x `PASSED`

- [ ] **Step 5: Commit**

```bash
git add modules/output_validator.py tests/test_output_validator.py
git commit -m "feat: add ProviderFailure and ValidationError with TDD"
```

---

## Task 3: Frontmatter parsing (TDD)

**Files:**
- Modify: `modules/output_validator.py`
- Modify: `tests/test_output_validator.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_output_validator.py`:

```python
from pathlib import Path
from modules.output_validator import OutputValidator


def _write_md(path: Path, meta: dict, body: str) -> None:
    """Write a markdown file with YAML frontmatter to path."""
    import frontmatter as fm
    post = fm.Post(body, **meta)
    path.write_text(fm.dumps(post), encoding="utf-8")


_VALID_META = {
    "provider": "openai",
    "query": "What is quantum computing?",
    "stream": "quantum-computing",
    "retrieved_at": "2026-04-04T12:00:00",
    "model": "o3-deep-research",
    "token_count": 1234,
}

_VALID_BODY = "x" * 600  # well above MIN_RESEARCH_CONTENT_LENGTH


def _engine():
    return OutputValidator.__new__(OutputValidator)


class TestFrontmatterParsing:
    def test_missing_file_returns_provider_failure(self, tmp_path):
        engine = _engine()
        result = engine._check_heuristics("openai", tmp_path / "openai.md")
        assert isinstance(result, ProviderFailure)
        assert result.provider == "openai"
        assert result.phase == "heuristics"
        assert "No output file found" in result.reason

    def test_malformed_frontmatter_returns_provider_failure(self, tmp_path):
        path = tmp_path / "openai.md"
        path.write_text("---\n: bad: yaml: [\n---\nbody", encoding="utf-8")
        engine = _engine()
        result = engine._check_heuristics("openai", path)
        assert isinstance(result, ProviderFailure)
        assert "frontmatter" in result.reason.lower()

    def test_valid_file_returns_meta_and_body(self, tmp_path):
        path = tmp_path / "openai.md"
        _write_md(path, _VALID_META, _VALID_BODY)
        engine = _engine()
        result = engine._check_heuristics("openai", path)
        assert isinstance(result, tuple)
        meta, body = result
        assert meta["provider"] == "openai"
        assert body == _VALID_BODY
```

- [ ] **Step 2: Run to confirm they fail**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_output_validator.py::TestFrontmatterParsing -v
```

Expected: `ERROR — OutputValidator has no attribute '_check_heuristics'`

- [ ] **Step 3: Add _check_heuristics skeleton to OutputValidator**

Add this method inside `OutputValidator`, after `__init__`:

```python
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
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_output_validator.py::TestFrontmatterParsing -v
```

Expected: 3 x `PASSED`

- [ ] **Step 5: Commit**

```bash
git add modules/output_validator.py tests/test_output_validator.py
git commit -m "feat: implement frontmatter parsing with TDD"
```

---

## Task 4: Schema validation and content checks (TDD)

**Files:**
- Modify: `tests/test_output_validator.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_output_validator.py`:

```python
class TestSchemaAndContentValidation:
    def test_missing_required_field_returns_failure(self, tmp_path):
        engine = _engine()
        meta = {**_VALID_META}
        del meta["model"]
        path = tmp_path / "openai.md"
        _write_md(path, meta, _VALID_BODY)
        result = engine._check_heuristics("openai", path)
        assert isinstance(result, ProviderFailure)
        assert "'model'" in result.reason

    def test_zero_token_count_returns_failure(self, tmp_path):
        engine = _engine()
        meta = {**_VALID_META, "token_count": 0}
        path = tmp_path / "openai.md"
        _write_md(path, meta, _VALID_BODY)
        result = engine._check_heuristics("openai", path)
        assert isinstance(result, ProviderFailure)
        assert "token_count" in result.reason

    def test_negative_token_count_returns_failure(self, tmp_path):
        engine = _engine()
        meta = {**_VALID_META, "token_count": -1}
        path = tmp_path / "openai.md"
        _write_md(path, meta, _VALID_BODY)
        result = engine._check_heuristics("openai", path)
        assert isinstance(result, ProviderFailure)
        assert "token_count" in result.reason

    def test_short_content_returns_failure(self, tmp_path):
        engine = _engine()
        path = tmp_path / "openai.md"
        _write_md(path, _VALID_META, "too short")
        result = engine._check_heuristics("openai", path)
        assert isinstance(result, ProviderFailure)
        assert "too short" in result.reason

    def test_short_content_message_includes_char_count(self, tmp_path):
        engine = _engine()
        body = "x" * 10
        path = tmp_path / "openai.md"
        _write_md(path, _VALID_META, body)
        result = engine._check_heuristics("openai", path)
        assert "10 chars" in result.reason

    @pytest.mark.parametrize("pattern", [
        "I cannot help with that.",
        "I'm unable to assist.",
        "I am unable to do this.",
        "Error: something went wrong",
        "I don't have access to current data.",
        "As an AI language model,",
    ])
    def test_refusal_patterns_return_failure(self, tmp_path, pattern):
        engine = _engine()
        body = pattern + " " + ("x" * 600)
        path = tmp_path / "openai.md"
        _write_md(path, _VALID_META, body)
        result = engine._check_heuristics("openai", path)
        assert isinstance(result, ProviderFailure)
        assert "refusal" in result.reason
```

- [ ] **Step 2: Run to confirm they pass (logic already in _check_heuristics)**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_output_validator.py::TestSchemaAndContentValidation -v
```

Expected: all `PASSED` — the logic was already implemented in Task 3.

- [ ] **Step 3: Commit**

```bash
git add tests/test_output_validator.py
git commit -m "test: add schema and content validation tests"
```

---

## Task 5: Collect all heuristic failures and validate() orchestration (TDD)

**Files:**
- Modify: `modules/output_validator.py`
- Modify: `tests/test_output_validator.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_output_validator.py`:

```python
from unittest.mock import MagicMock, patch


def _write_valid_provider(directory: Path, provider: str) -> None:
    meta = {**_VALID_META, "provider": provider}
    _write_md(directory / f"{provider}.md", meta, _VALID_BODY)


class TestValidateOrchestration:
    def test_all_missing_files_raises_with_all_three_failures(self, tmp_path, monkeypatch):
        import config
        monkeypatch.setattr(config, "RAW_OUTPUT_DIR", tmp_path)
        engine = OutputValidator.__new__(OutputValidator)
        stream_dir = tmp_path / "quantum-computing"
        stream_dir.mkdir()
        # No files written — all 3 will fail
        with pytest.raises(ValidationError) as exc_info:
            engine.validate("quantum-computing")
        failures = exc_info.value.failures
        providers = {f.provider for f in failures}
        assert providers == {"openai", "gemini", "perplexity"}

    def test_one_invalid_file_raises_with_that_provider(self, tmp_path, monkeypatch):
        import config
        monkeypatch.setattr(config, "RAW_OUTPUT_DIR", tmp_path)
        stream_dir = tmp_path / "quantum-computing"
        stream_dir.mkdir()
        _write_valid_provider(stream_dir, "openai")
        _write_valid_provider(stream_dir, "perplexity")
        # gemini file missing
        engine = OutputValidator.__new__(OutputValidator)
        with pytest.raises(ValidationError) as exc_info:
            engine.validate("quantum-computing")
        assert len(exc_info.value.failures) == 1
        assert exc_info.value.failures[0].provider == "gemini"

    def test_all_valid_calls_phase2(self, tmp_path, monkeypatch):
        import config
        monkeypatch.setattr(config, "RAW_OUTPUT_DIR", tmp_path)
        stream_dir = tmp_path / "quantum-computing"
        stream_dir.mkdir()
        for provider in ("openai", "gemini", "perplexity"):
            _write_valid_provider(stream_dir, provider)
        engine = OutputValidator.__new__(OutputValidator)
        # Mock phase 2 to return no failures
        engine._check_relevance = MagicMock(return_value=[])
        results = engine.validate("quantum-computing")
        assert len(results) == 3
        assert engine._check_relevance.called

    def test_phase2_failure_raises_validation_error(self, tmp_path, monkeypatch):
        import config
        monkeypatch.setattr(config, "RAW_OUTPUT_DIR", tmp_path)
        stream_dir = tmp_path / "quantum-computing"
        stream_dir.mkdir()
        for provider in ("openai", "gemini", "perplexity"):
            _write_valid_provider(stream_dir, provider)
        engine = OutputValidator.__new__(OutputValidator)
        engine._check_relevance = MagicMock(return_value=[
            ProviderFailure("gemini", "relevance", "Off topic")
        ])
        with pytest.raises(ValidationError) as exc_info:
            engine.validate("quantum-computing")
        assert exc_info.value.failures[0].provider == "gemini"
        assert exc_info.value.failures[0].phase == "relevance"
```

- [ ] **Step 2: Run to confirm they fail**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_output_validator.py::TestValidateOrchestration -v
```

Expected: `FAILED` — `NotImplementedError` from `validate()`

- [ ] **Step 3: Implement validate() in output_validator.py**

Replace the `validate()` stub with:

```python
def validate(self, stream: str) -> list[ResearchOutput]:
    """
    Validate all 3 provider outputs for a given stream.
    Returns list[ResearchOutput] on success.
    Raises ValidationError with all failures if any phase fails.
    """
    failures: list[ProviderFailure] = []
    parsed: dict[str, tuple[dict, str]] = {}

    for provider in PROVIDERS:
        path = RAW_OUTPUT_DIR / stream / f"{provider}.md"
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
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_output_validator.py::TestValidateOrchestration -v
```

Expected: 4 x `PASSED`

- [ ] **Step 5: Run full suite**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_output_validator.py -v -m "not integration"
```

Expected: all `PASSED`

- [ ] **Step 6: Commit**

```bash
git add modules/output_validator.py tests/test_output_validator.py
git commit -m "feat: implement validate() orchestration with TDD"
```

---

## Task 6: Relevance response parser (TDD)

**Files:**
- Modify: `modules/output_validator.py`
- Modify: `tests/test_output_validator.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_output_validator.py`:

```python
class TestRelevanceResponseParser:
    def _engine(self):
        return OutputValidator.__new__(OutputValidator)

    def test_all_yes_returns_empty_list(self):
        engine = self._engine()
        text = "openai: YES\ngemini: YES\nperplexity: YES"
        result = engine._parse_relevance_response(text)
        assert result == []

    def test_one_no_returns_one_failure(self):
        engine = self._engine()
        text = "openai: YES\ngemini: NO — Response discusses classical computing, not quantum\nperplexity: YES"
        result = engine._parse_relevance_response(text)
        assert len(result) == 1
        assert result[0].provider == "gemini"
        assert result[0].phase == "relevance"
        assert "classical computing" in result[0].reason

    def test_all_no_returns_three_failures(self):
        engine = self._engine()
        text = (
            "openai: NO — Off topic\n"
            "gemini: NO — Irrelevant\n"
            "perplexity: NO — Wrong subject"
        )
        result = engine._parse_relevance_response(text)
        assert len(result) == 3
        providers = {f.provider for f in result}
        assert providers == {"openai", "gemini", "perplexity"}

    def test_yes_with_caveats_still_passes(self):
        engine = self._engine()
        text = "openai: YES (with some caveats)\ngemini: YES\nperplexity: YES"
        result = engine._parse_relevance_response(text)
        assert result == []
```

- [ ] **Step 2: Run to confirm they fail**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_output_validator.py::TestRelevanceResponseParser -v
```

Expected: `ERROR — OutputValidator has no attribute '_parse_relevance_response'`

- [ ] **Step 3: Add _parse_relevance_response and _check_relevance to output_validator.py**

Add these two methods to `OutputValidator` after `validate()`:

```python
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
```

- [ ] **Step 4: Run tests to confirm they pass**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_output_validator.py::TestRelevanceResponseParser -v
```

Expected: 4 x `PASSED`

- [ ] **Step 5: Run full suite**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_output_validator.py -v -m "not integration"
```

Expected: all `PASSED`

- [ ] **Step 6: Commit**

```bash
git add modules/output_validator.py tests/test_output_validator.py
git commit -m "feat: implement relevance response parser and Claude check with TDD"
```

---

## Task 7: Integration test — real files, real Claude API

**Files:**
- Modify: `tests/test_output_validator.py`

- [ ] **Step 1: Append integration test**

Append to `tests/test_output_validator.py`:

```python
@pytest.mark.integration
class TestOutputValidatorIntegration:
    def test_valid_on_topic_files_return_three_research_outputs(self, tmp_path, monkeypatch):
        """Real Claude API call. Requires ANTHROPIC_API_KEY in .env."""
        import config
        monkeypatch.setattr(config, "RAW_OUTPUT_DIR", tmp_path)

        stream_dir = tmp_path / "quantum-computing"
        stream_dir.mkdir()

        on_topic_body = (
            "Quantum computing is a type of computation that harnesses quantum mechanical "
            "phenomena such as superposition and entanglement to perform operations on data. "
            "Unlike classical bits which are either 0 or 1, qubits can exist in superposition. "
            "Key applications include cryptography, drug discovery, and optimization problems. "
            "Major players include IBM, Google, and various startups. "
            "Current quantum computers are in the NISQ (Noisy Intermediate-Scale Quantum) era. "
        ) * 3  # repeat to exceed MIN_RESEARCH_CONTENT_LENGTH easily

        for provider in ("openai", "gemini", "perplexity"):
            meta = {**_VALID_META, "provider": provider}
            _write_md(stream_dir / f"{provider}.md", meta, on_topic_body)

        validator = OutputValidator()
        results = validator.validate("quantum-computing")

        assert len(results) == 3
        providers = {r.provider for r in results}
        assert providers == {"openai", "gemini", "perplexity"}
        for result in results:
            assert result.query == "What is quantum computing?"
            assert result.stream == "quantum-computing"
            assert len(result.content) > 0

    def test_off_topic_file_raises_validation_error(self, tmp_path, monkeypatch):
        """Real Claude API call — verifies relevance check actually catches bad content."""
        import config
        monkeypatch.setattr(config, "RAW_OUTPUT_DIR", tmp_path)

        stream_dir = tmp_path / "quantum-computing"
        stream_dir.mkdir()

        on_topic_body = (
            "Quantum computing uses qubits and superposition. Entanglement enables "
            "faster computation for certain problem classes. Applications in cryptography. "
        ) * 10

        off_topic_body = (
            "The best pasta recipes include carbonara, amatriciana, and cacio e pepe. "
            "Italian cuisine relies heavily on fresh ingredients and simple techniques. "
            "Olive oil, garlic, and tomatoes are staple ingredients in Italian cooking. "
        ) * 10

        _write_md(stream_dir / "openai.md", {**_VALID_META, "provider": "openai"}, on_topic_body)
        _write_md(stream_dir / "gemini.md", {**_VALID_META, "provider": "gemini"}, off_topic_body)
        _write_md(stream_dir / "perplexity.md", {**_VALID_META, "provider": "perplexity"}, on_topic_body)

        validator = OutputValidator()
        with pytest.raises(ValidationError) as exc_info:
            validator.validate("quantum-computing")

        failing_providers = {f.provider for f in exc_info.value.failures}
        assert "gemini" in failing_providers
```

- [ ] **Step 2: Run integration tests**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_output_validator.py -v -m integration
```

Expected: 2 x `PASSED`

- [ ] **Step 3: Run full unit suite to confirm nothing broken**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_output_validator.py -v -m "not integration"
```

Expected: all `PASSED`

- [ ] **Step 4: Commit**

```bash
git add tests/test_output_validator.py
git commit -m "test: add integration tests for OutputValidator"
```

---

## Self-Review

**Spec coverage:**
- [x] Reads `outputs/raw/{stream}/{provider}.md` — Task 5 (`validate()`)
- [x] YAML frontmatter parsing — Task 3 (`_check_heuristics`)
- [x] File exists check — Task 3
- [x] Schema validation (all 6 fields) — Task 3 + Task 4
- [x] `token_count` integer > 0 — Task 4
- [x] Content length ≥ 500 chars — Task 4
- [x] Refusal detection (6 patterns, first 300 chars) — Task 4
- [x] Collect ALL heuristic failures before raising — Task 5
- [x] Phase 2 single Claude API call — Task 6
- [x] Relevance response parser — Task 6
- [x] `ValidationError` with `list[ProviderFailure]` — Task 2
- [x] Returns `list[ResearchOutput]` on success — Task 5
- [x] `ProviderFailure` with provider/phase/reason — Task 2
- [x] Config constants — Task 1
- [x] `python-frontmatter` dependency — Task 1
- [x] Integration test (valid + invalid) — Task 7

**Gaps:** None.

**Type consistency:** `_check_heuristics` returns `tuple[dict, str] | ProviderFailure` — used correctly in `validate()` with `isinstance(result, ProviderFailure)`. `parsed` dict typed as `dict[str, tuple[dict, str]]` — accessed consistently as `parsed[provider][0]` (meta) and `parsed[provider][1]` (body). `_parse_relevance_response` returns `list[ProviderFailure]` — consumed correctly by `_check_relevance` and `validate()`.
