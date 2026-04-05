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


from unittest.mock import MagicMock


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
