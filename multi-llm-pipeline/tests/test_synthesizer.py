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
