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
