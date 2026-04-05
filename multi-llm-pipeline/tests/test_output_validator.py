import pytest
from pathlib import Path
from modules.output_validator import ProviderFailure, ValidationError, OutputValidator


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
