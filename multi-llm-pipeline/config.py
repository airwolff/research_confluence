from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

BASE_DIR = Path(__file__).parent
PROMPTS_DIR = BASE_DIR / "prompts"
OUTPUTS_DIR = BASE_DIR / "outputs"

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

SUPPORTED_MODELS = {
    "claude-opus-4-6": "anthropic",
    "claude-sonnet-4-6": "anthropic",
    "claude-haiku-4-5": "anthropic",
    "gpt-4o": "openai",
    "gpt-4o-mini": "openai",
    "o1": "openai",
    "o3-mini": "openai",
}

DEFAULT_MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.7

# Synthesis Engine (Module 3)
SYNTHESIS_MODEL = "claude-sonnet-4-6"
MAX_INPUT_TOKENS_PER_SOURCE = 30_000   # character approx: multiply by 4
SYNTHESIS_OUTPUT_DIR = OUTPUTS_DIR / "synthesis"

# Research Output Validator (Module 2)
MIN_RESEARCH_CONTENT_LENGTH = 500       # minimum body chars per provider
RELEVANCE_CHECK_EXCERPT_LENGTH = 1_000  # chars sent to Claude per provider
RAW_OUTPUT_DIR = OUTPUTS_DIR / "raw"
