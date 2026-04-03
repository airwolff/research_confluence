# Synthesis Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement Module 3 — a synthesis engine that receives three deep research outputs (OpenAI, Gemini, Perplexity), sends them to Claude in a single API call, and writes a structured 8-section Markdown document to disk.

**Architecture:** `SynthesisEngine.run()` accepts a list of `ResearchOutput` objects, truncates any that exceed the per-source character limit, builds a formatted user message, calls Claude Sonnet 4.6 with a system prompt from `prompts/synthesis.txt`, writes the response to `outputs/synthesis/{stream}.md`, and returns a `SynthesisResult` dataclass. Confidence labels (`[✓]` `[~]` `[?]`) are applied by Claude based on source agreement instructions in the prompt.

**Tech Stack:** Python 3.12, `anthropic` SDK, `pytest`, `unittest.mock`

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `modules/runner.py` | Modify | Add `ResearchOutput` dataclass (Module 1 stub) |
| `config.py` | Modify | Add `SYNTHESIS_MODEL`, `MAX_INPUT_TOKENS_PER_SOURCE`, `SYNTHESIS_OUTPUT_DIR` |
| `prompts/synthesis.txt` | Modify | Write the Claude system prompt |
| `modules/synthesizer.py` | Create | `SynthesisResult`, `SynthesisError`, `SynthesisEngine` |
| `tests/__init__.py` | Create | Empty — makes tests/ a package |
| `tests/test_synthesizer.py` | Create | Unit + integration tests |
| `tests/conftest.py` | Create | `pytest` marker config for integration tests |

---

## Task 1: Add ResearchOutput to modules/runner.py

**Files:**
- Modify: `modules/runner.py`
- Test: `tests/test_synthesizer.py` (import check only)

- [ ] **Step 1: Read runner.py to understand current state**

```bash
cat modules/runner.py
```

- [ ] **Step 2: Add ResearchOutput dataclass**

Replace the contents of `modules/runner.py` with:

```python
"""
Module 1 — Research Runner

Runs the research prompt against OpenAI, Gemini, and Perplexity deep research APIs.
ResearchOutput is defined here and consumed by Module 3 (Synthesis Engine).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass
class ResearchOutput:
    provider: str        # "openai" | "gemini" | "perplexity"
    content: str         # raw text from deep research API
    query: str
    stream: str          # filesystem-safe run label
    retrieved_at: datetime
```

- [ ] **Step 3: Create tests/ package**

```bash
mkdir -p tests
touch tests/__init__.py
```

- [ ] **Step 4: Write a failing import test**

Create `tests/test_synthesizer.py`:

```python
from modules.runner import ResearchOutput
from datetime import datetime


def make_output(
    provider: str = "openai",
    content: str = "Quantum computing uses qubits for computation.",
    query: str = "What is quantum computing?",
    stream: str = "quantum-computing",
) -> ResearchOutput:
    return ResearchOutput(
        provider=provider,
        content=content,
        query=query,
        stream=stream,
        retrieved_at=datetime.now(),
    )


def test_research_output_fields():
    output = make_output()
    assert output.provider == "openai"
    assert output.stream == "quantum-computing"
    assert isinstance(output.retrieved_at, datetime)
```

- [ ] **Step 5: Run test to verify it passes**

```bash
cd /Users/andywolff/Desktop/projects/research/multi-llm-pipeline
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_synthesizer.py::test_research_output_fields -v
```

Expected: `PASSED`

- [ ] **Step 6: Commit**

```bash
git add modules/runner.py tests/__init__.py tests/test_synthesizer.py
git commit -m "feat: add ResearchOutput dataclass and test scaffold"
```

---

## Task 2: Update config.py

**Files:**
- Modify: `config.py`

- [ ] **Step 1: Add synthesis constants to config.py**

Open `config.py` and append after the existing constants:

```python
# Synthesis Engine (Module 3)
SYNTHESIS_MODEL = "claude-sonnet-4-6"
MAX_INPUT_TOKENS_PER_SOURCE = 30_000   # character approx: multiply by 4
SYNTHESIS_OUTPUT_DIR = OUTPUTS_DIR / "synthesis"
```

- [ ] **Step 2: Verify import works**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/python -c "
from config import SYNTHESIS_MODEL, MAX_INPUT_TOKENS_PER_SOURCE, SYNTHESIS_OUTPUT_DIR
print(SYNTHESIS_MODEL, MAX_INPUT_TOKENS_PER_SOURCE, SYNTHESIS_OUTPUT_DIR)
"
```

Expected: `claude-sonnet-4-6 30000 .../outputs/synthesis`

- [ ] **Step 3: Commit**

```bash
git add config.py
git commit -m "feat: add synthesis engine config constants"
```

---

## Task 3: Write prompts/synthesis.txt

**Files:**
- Modify: `prompts/synthesis.txt`

- [ ] **Step 1: Write the system prompt**

Replace the contents of `prompts/synthesis.txt` with:

```
You are a rigorous research synthesizer. You will receive three deep research reports on the same query from different sources. Synthesize them into a single authoritative document using exactly this structure:

# {query title}

## Meta
List: stream label, date, sources used (OpenAI o3-deep-research, Gemini Deep Research, Perplexity Sonar Deep Research), original query.

## Summary
2-3 sentences. Claude's synthesized verdict on the topic. Write this last but place it second.

## Key Findings
Bulleted list. Each finding must be source-attributed and tagged with a confidence label:
- [✓] Finding — all 3 sources agree (high confidence)
- [~] Finding — 2 of 3 sources agree (medium confidence)
- [?] Finding — only 1 source claims this (low confidence, likely requires verification)

## Consensus
Narrative paragraph covering what all three sources agree on without contradiction.

## Divergence
Bulleted list of conflicts between sources. For each conflict: state what each source says, then state your resolution explicitly.

## Evidence
Collapsed citation list. Assign a label to each unique source or claim (e.g. [E1], [E2]). Where multiple sources cite the same fact, merge them under one label. Reference these labels in Key Findings where applicable.

## Open Gaps
Bulleted list of questions the research did not resolve, contradictions that could not be reconciled, or areas where all sources lacked depth.

## Priority Actions
Bulleted list of concrete next steps supported by the research. Omit this section entirely if the research does not support actionable recommendations.

Rules:
- Do not invent facts not present in the source reports
- Single-source [?] claims in Key Findings are potential hallucinations — flag them clearly
- Keep Summary to 2-3 sentences maximum
- Every Key Finding must have a confidence label
- If sources contradict each other in Divergence, always state your resolution explicitly — do not leave conflicts open
```

- [ ] **Step 2: Verify file is non-empty**

```bash
wc -c prompts/synthesis.txt
```

Expected: number greater than 0

- [ ] **Step 3: Commit**

```bash
git add prompts/synthesis.txt
git commit -m "feat: write synthesis system prompt with confidence labeling"
```

---

## Task 4: Implement truncation logic (TDD)

**Files:**
- Create: `modules/synthesizer.py`
- Modify: `tests/test_synthesizer.py`

- [ ] **Step 1: Write failing truncation tests**

Append to `tests/test_synthesizer.py`:

```python
import pytest
from modules.synthesizer import SynthesisEngine
from config import MAX_INPUT_TOKENS_PER_SOURCE

_MAX_CHARS = MAX_INPUT_TOKENS_PER_SOURCE * 4  # 1 token ≈ 4 characters


class TestTruncation:
    def _engine(self):
        """Create engine without calling __init__ (no API client needed)."""
        return SynthesisEngine.__new__(SynthesisEngine)

    def test_short_content_not_truncated(self):
        engine = self._engine()
        content = "Short research content."
        result, was_truncated = engine._truncate(content)
        assert result == content
        assert was_truncated is False

    def test_long_content_is_truncated(self):
        engine = self._engine()
        content = "x" * (_MAX_CHARS + 1000)
        result, was_truncated = engine._truncate(content)
        assert len(result) == _MAX_CHARS
        assert was_truncated is True

    def test_content_at_exact_limit_not_truncated(self):
        engine = self._engine()
        content = "x" * _MAX_CHARS
        result, was_truncated = engine._truncate(content)
        assert was_truncated is False
        assert len(result) == _MAX_CHARS
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_synthesizer.py::TestTruncation -v
```

Expected: `ERROR` — `ModuleNotFoundError: No module named 'modules.synthesizer'`

- [ ] **Step 3: Create modules/synthesizer.py with truncation logic**

```python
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
        self._system_prompt = (PROMPTS_DIR / "synthesis.txt").read_text()

    def _truncate(self, content: str) -> tuple[str, bool]:
        """Return (content, was_truncated). Truncates to _MAX_CHARS_PER_SOURCE."""
        if len(content) > _MAX_CHARS_PER_SOURCE:
            return content[:_MAX_CHARS_PER_SOURCE], True
        return content, False

    def run(self, research_outputs: list[ResearchOutput]) -> SynthesisResult:
        raise NotImplementedError
```

- [ ] **Step 4: Run truncation tests to verify they pass**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_synthesizer.py::TestTruncation -v
```

Expected: 3 x `PASSED`

- [ ] **Step 5: Commit**

```bash
git add modules/synthesizer.py tests/test_synthesizer.py
git commit -m "feat: implement truncation logic with TDD"
```

---

## Task 5: Implement user message builder (TDD)

**Files:**
- Modify: `modules/synthesizer.py`
- Modify: `tests/test_synthesizer.py`

- [ ] **Step 1: Write failing message builder tests**

Append to `tests/test_synthesizer.py`:

```python
class TestBuildUserMessage:
    def _engine(self):
        return SynthesisEngine.__new__(SynthesisEngine)

    def test_message_contains_all_three_provider_labels(self):
        engine = self._engine()
        outputs = [
            make_output("openai"),
            make_output("gemini"),
            make_output("perplexity"),
        ]
        message, truncated = engine._build_user_message(outputs)
        assert "SOURCE 1: OpenAI o3-deep-research" in message
        assert "SOURCE 2: Gemini Deep Research" in message
        assert "SOURCE 3: Perplexity Sonar Deep Research" in message
        assert truncated is False

    def test_message_contains_content_from_each_provider(self):
        engine = self._engine()
        outputs = [
            make_output("openai", content="OpenAI content here."),
            make_output("gemini", content="Gemini content here."),
            make_output("perplexity", content="Perplexity content here."),
        ]
        message, _ = engine._build_user_message(outputs)
        assert "OpenAI content here." in message
        assert "Gemini content here." in message
        assert "Perplexity content here." in message

    def test_message_flags_truncation_when_any_source_is_long(self):
        engine = self._engine()
        long_content = "x" * (_MAX_CHARS + 1)
        outputs = [
            make_output("openai", content=long_content),
            make_output("gemini"),
            make_output("perplexity"),
        ]
        _, truncated = engine._build_user_message(outputs)
        assert truncated is True

    def test_message_not_truncated_when_all_within_limit(self):
        engine = self._engine()
        outputs = [
            make_output("openai", content="Short content."),
            make_output("gemini", content="Short content."),
            make_output("perplexity", content="Short content."),
        ]
        _, truncated = engine._build_user_message(outputs)
        assert truncated is False
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_synthesizer.py::TestBuildUserMessage -v
```

Expected: `ERROR` — `SynthesisEngine has no attribute '_build_user_message'`

- [ ] **Step 3: Add _build_user_message to synthesizer.py**

Add this method to `SynthesisEngine`, after `_truncate`:

```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_synthesizer.py::TestBuildUserMessage -v
```

Expected: 4 x `PASSED`

- [ ] **Step 5: Commit**

```bash
git add modules/synthesizer.py tests/test_synthesizer.py
git commit -m "feat: implement user message builder with TDD"
```

---

## Task 6: Implement input validation guard (TDD)

**Files:**
- Modify: `modules/synthesizer.py`
- Modify: `tests/test_synthesizer.py`

- [ ] **Step 1: Write failing validation test**

Append to `tests/test_synthesizer.py`:

```python
class TestRunValidation:
    def _engine(self):
        return SynthesisEngine.__new__(SynthesisEngine)

    def test_all_empty_inputs_raise_value_error(self):
        engine = self._engine()
        outputs = [
            make_output("openai", content=""),
            make_output("gemini", content="   "),
            make_output("perplexity", content="\n"),
        ]
        with pytest.raises(ValueError, match="empty"):
            engine.run(outputs)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_synthesizer.py::TestRunValidation -v
```

Expected: `FAILED` — `NotImplementedError`

- [ ] **Step 3: Add validation to run() in synthesizer.py**

Replace the `run()` method stub with:

```python
def run(self, research_outputs: list[ResearchOutput]) -> SynthesisResult:
    if not any(r.content.strip() for r in research_outputs):
        raise ValueError("All research outputs are empty — nothing to synthesize.")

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
    output_path.write_text(document)

    return SynthesisResult(
        stream=stream,
        query=query,
        document=document,
        output_path=output_path,
        model_used=SYNTHESIS_MODEL,
        tokens_used=tokens_used,
        truncated=truncated,
    )
```

- [ ] **Step 4: Run validation test to verify it passes**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_synthesizer.py::TestRunValidation -v
```

Expected: `PASSED`

- [ ] **Step 5: Run all unit tests to confirm nothing broken**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_synthesizer.py -v -m "not integration"
```

Expected: all `PASSED`

- [ ] **Step 6: Commit**

```bash
git add modules/synthesizer.py tests/test_synthesizer.py
git commit -m "feat: implement run() with validation guard and Claude API call"
```

---

## Task 7: Integration test — real Claude API call

**Files:**
- Create: `tests/conftest.py`
- Modify: `tests/test_synthesizer.py`

- [ ] **Step 1: Create conftest.py for pytest marker**

Create `tests/conftest.py`:

```python
import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: marks tests that make real API calls (deselect with -m 'not integration')",
    )
```

- [ ] **Step 2: Write integration test**

Append to `tests/test_synthesizer.py`:

```python
@pytest.mark.integration
class TestSynthesisEngineIntegration:
    def test_run_returns_valid_result_and_writes_file(self, tmp_path, monkeypatch):
        """Real Claude API call. Requires ANTHROPIC_API_KEY in .env."""
        import config
        monkeypatch.setattr(config, "SYNTHESIS_OUTPUT_DIR", tmp_path)

        outputs = [
            make_output(
                "openai",
                content="Quantum computing uses qubits. Superposition allows qubits to be 0 and 1 simultaneously. Key applications include cryptography and drug discovery.",
            ),
            make_output(
                "gemini",
                content="Quantum computers leverage superposition and entanglement. They outperform classical computers on optimization problems. Cryptography and material simulation are major use cases.",
            ),
            make_output(
                "perplexity",
                content="Quantum computing is based on quantum mechanics principles. Qubits enable parallel computation. Promising applications are in cryptography, logistics, and pharmaceutical research.",
            ),
        ]

        engine = SynthesisEngine()
        result = engine.run(outputs)

        # Structural assertions
        assert isinstance(result, SynthesisResult)
        assert result.stream == "quantum-computing"
        assert result.query == "What is quantum computing?"
        assert result.model_used == "claude-sonnet-4-6"
        assert result.tokens_used > 0
        assert result.truncated is False

        # File written to disk
        assert result.output_path.exists()
        on_disk = result.output_path.read_text()
        assert on_disk == result.document

        # All 8 section headers present
        required_sections = [
            "## Meta",
            "## Summary",
            "## Key Findings",
            "## Consensus",
            "## Divergence",
            "## Evidence",
            "## Open Gaps",
        ]
        for section in required_sections:
            assert section in result.document, f"Missing section: {section}"

        # Confidence labels present in Key Findings
        assert any(
            label in result.document for label in ["[✓]", "[~]", "[?]"]
        ), "No confidence labels found in synthesis output"
```

- [ ] **Step 3: Run integration test**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_synthesizer.py -v -m integration
```

Expected: `PASSED` — real `.md` written, all 8 sections present, confidence labels present.

- [ ] **Step 4: Run full test suite (excluding integration) to confirm clean**

```bash
/Users/andywolff/Desktop/projects/research/.venv/bin/pytest tests/test_synthesizer.py -v -m "not integration"
```

Expected: all `PASSED`, no warnings.

- [ ] **Step 5: Final commit**

```bash
git add tests/conftest.py tests/test_synthesizer.py
git commit -m "test: add integration test for SynthesisEngine.run()"
```

---

## Self-Review

**Spec coverage:**
- [x] `ResearchOutput` dataclass — Task 1
- [x] `SynthesisResult` dataclass — Task 4
- [x] `SynthesisError` exception — Task 4
- [x] Truncation to `MAX_INPUT_TOKENS_PER_SOURCE` with warning — Tasks 4-5
- [x] `truncated=True` flag — Task 5
- [x] `synthesis.txt` system prompt with section schema — Task 3
- [x] Confidence labels `[✓]` `[~]` `[?]` in prompt — Task 3
- [x] Single Claude API call — Task 6
- [x] Write to `outputs/synthesis/{stream}.md` — Task 6
- [x] `SynthesisError` on API failure — Task 6
- [x] `ValueError` on all-empty inputs — Task 6
- [x] Auto-create output directory — Task 6
- [x] `ResearchOutput` importable from `runner.py` — Task 1
- [x] Config additions — Task 2

**Gaps:** None identified.

**Type consistency:** `ResearchOutput` defined in Task 1, imported in Task 4 (`from modules.runner import ResearchOutput`), used consistently as `list[ResearchOutput]` in all tasks. `SynthesisResult` defined in Task 4 and returned from `run()` in Task 6. `_truncate` returns `tuple[str, bool]` in Task 4, consumed correctly in `_build_user_message` in Task 5.
