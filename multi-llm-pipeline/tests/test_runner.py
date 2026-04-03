from modules.runner import ResearchOutput
from datetime import datetime


def test_research_output_fields():
    output = ResearchOutput(
        provider="openai",
        content="Quantum computing uses qubits for computation.",
        query="What is quantum computing?",
        stream="quantum-computing",
        retrieved_at=datetime(2026, 4, 3, 12, 0, 0),
    )
    assert output.provider == "openai"
    assert output.stream == "quantum-computing"
    assert isinstance(output.retrieved_at, datetime)
