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
