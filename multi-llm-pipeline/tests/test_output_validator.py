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
