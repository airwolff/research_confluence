# research_confluence

A multi-LLM research pipeline that runs queries against three deep research APIs, synthesizes the results with Claude, and produces structured knowledge base documents ready for use in Claude Projects.

## How it works

```
Query
  │
  ├── OpenAI o3-deep-research
  ├── Gemini Deep Research        ──► Normalize ──► Claude Synthesis ──► .md
  └── Perplexity Sonar Deep Research
```

Each research run produces a synthesis document with a consistent structure:

- **Summary** — Claude's 2-3 sentence verdict
- **Key Findings** — source-attributed, bulleted
- **Consensus** — where all three sources agree
- **Divergence** — conflicts, with Claude's resolution
- **Evidence** — collapsed citations with labels
- **Open Gaps** — what the research didn't resolve
- **Priority Actions** — concrete next steps

An index document is generated across all runs, tracking dependencies, decision logs, and open gaps by stream.

## Modules

| # | Module | Description |
|---|---|---|
| 0 | Prompt Workshop | Builds the research prompt via 3-LLM collaboration with the user |
| 1 | Research Runner | Runs the prompt against OpenAI, Gemini, and Perplexity deep research APIs |
| 2 | Input Validator | Parses, normalizes, and validates the three research outputs |
| 3 | Synthesis Engine | Uses Claude to synthesize the three reports into one structured document |
| 4 | Second-pass Checker | Mechanical integrity check — attribution mismatches, verdict contradictions, orphaned actions |
| 5 | Index Generator | Produces a lightweight cross-reference index across all stream synthesis docs |
| 6 | CLI | Command-line interface |
| 7 | Web UI | FastAPI + React interface |

## Stack

- Python 3.12
- [anthropic](https://github.com/anthropics/anthropic-sdk-python) — synthesis (Claude Sonnet 4.6)
- [openai](https://github.com/openai/openai-python) — deep research runner
- [google-generativeai](https://github.com/google/generative-ai-python) — deep research runner
- [fastapi](https://fastapi.tiangolo.com) + [uvicorn](https://www.uvicorn.org) — web UI server
- [typer](https://typer.tiangolo.com) + [rich](https://github.com/Textualize/rich) — CLI
- [pydantic](https://docs.pydantic.dev) — data validation

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/confluence.git
cd confluence
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your API keys:

```
ANTHROPIC_API_KEY=...
OPENAI_API_KEY=...
GEMINI_API_KEY=...
PERPLEXITY_API_KEY=...
```

## Output structure

```
outputs/
├── raw/
│   └── {stream}/
│       ├── openai.md
│       ├── gemini.md
│       └── perplexity.md
├── synthesis/
│   └── {stream}.md
└── consolidated/
    └── index.md
```

## Status

Under active development. See `docs/superpowers/specs/` for module design specs.
