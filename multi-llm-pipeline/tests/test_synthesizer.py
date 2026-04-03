from modules.runner import ResearchOutput
from datetime import datetime

_FIXED_DT = datetime(2026, 4, 3, 12, 0, 0)


def make_output(
    provider: str = "openai",
    content: str = "Quantum computing uses qubits for computation.",
    query: str = "What is quantum computing?",
    stream: str = "quantum-computing",
    retrieved_at: datetime = _FIXED_DT,
) -> ResearchOutput:
    return ResearchOutput(
        provider=provider,
        content=content,
        query=query,
        stream=stream,
        retrieved_at=retrieved_at,
    )


def test_research_output_fields():
    output = make_output()
    assert output.provider == "openai"
    assert output.stream == "quantum-computing"
    assert isinstance(output.retrieved_at, datetime)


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
