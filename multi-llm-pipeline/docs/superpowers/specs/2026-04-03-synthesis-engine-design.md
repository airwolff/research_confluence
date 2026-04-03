# Synthesis Engine Design — Module 3
**Date:** 2026-04-03  
**Status:** Approved  
**Module:** `modules/synthesizer.py`

---

## Context

The multi-llm-pipeline runs research queries against three deep research APIs (OpenAI, Gemini, Perplexity), then uses Claude to synthesize the three outputs into a single authoritative document. Module 3 is the synthesis step. Its output is the primary artifact consumed by downstream modules and uploaded to Claude Projects as a knowledge base document.

---

## Architecture & Data Flow

### Input

```python
@dataclass
class ResearchOutput:
    provider: str       # "openai" | "gemini" | "perplexity"
    content: str        # raw text from deep research API
    query: str
    stream: str         # filesystem-safe run label
    retrieved_at: datetime
```

Three `ResearchOutput` objects arrive — one per provider — either passed in memory from Module 1 or reconstructed by reading `outputs/raw/{stream}/` files from disk. Supporting both modes allows the synthesis step to be run independently.

`ResearchOutput` is defined in `modules/runner.py` (Module 1) and imported by the synthesizer.

### Output

```python
@dataclass
class SynthesisResult:
    stream: str
    query: str
    document: str       # full .md synthesis with section schema applied
    output_path: Path   # where it was written: outputs/synthesis/{stream}.md
    model_used: str     # e.g. "claude-sonnet-4-6"
    tokens_used: int
    truncated: bool     # True if any input was trimmed to MAX_INPUT_TOKENS_PER_SOURCE
```

### Flow

1. Receive 3 `ResearchOutput` objects
2. Truncate each to `MAX_INPUT_TOKENS_PER_SOURCE` (30,000 tokens) if needed — log warning, set `truncated=True`
3. Build prompt: system = `prompts/synthesis.txt`, user = 3 reports with provider labels
4. Single Claude API call → raw markdown response
5. Write to `outputs/synthesis/{stream}.md`
6. Return `SynthesisResult`

---

## Synthesis Output Schema

Every synthesis document produced by Module 3 follows this exact section structure. This schema is the contract that Modules 4 (Checker) and 5 (Index Generator) depend on.

```markdown
# {query}

## Meta
stream, date, models used, query

## Summary
2-3 sentence synthesis — Claude's verdict

## Key Findings
Bulleted, source-attributed findings with confidence labels:
- [✓] = all 3 sources agree (high confidence)
- [~] = 2 of 3 sources agree (medium confidence)
- [?] = only 1 source claims it (low confidence — flagged for review by Module 4)

## Consensus
Where all 3 sources agree

## Divergence
Where sources conflict, with Claude's resolution stated explicitly

## Evidence
Collapsed citations with labels (e.g. [E1], [E2])

## Open Gaps
What the research did not resolve

## Priority Actions
Concrete next steps (only if research supports them)
```

This schema is fixed. Module 5 (Index Generator) reads across all stream synthesis docs and indexes by: gaps, decisions, dependencies, and evidence labels.

---

## Prompt Design

### `prompts/synthesis.txt` (system prompt)

```
You are a rigorous research synthesizer. You will receive three deep research
reports on the same query from different sources. Synthesize them into a single
authoritative document using exactly this structure:

# {query}
## Meta
## Summary
## Key Findings
## Consensus
## Divergence
## Evidence
## Open Gaps
## Priority Actions

Rules:
- Collapse duplicate citations under a single evidence label (e.g. [E1], [E2])
- Where sources conflict, state the conflict explicitly and give your resolution
- Do not invent facts not present in the source reports
- Keep Summary to 2-3 sentences
- Priority Actions only if the research supports concrete next steps
- Tag every Key Finding with a confidence label:
  [✓] all 3 sources agree | [~] 2 of 3 agree | [?] only 1 source — single-source claims are likely hallucinations
```

### User message format

```
## SOURCE 1: OpenAI o3-deep-research
{content}

## SOURCE 2: Gemini Deep Research
{content}

## SOURCE 3: Perplexity Sonar Deep Research
{content}
```

Free reasoning is not constrained to JSON during generation — this preserves Claude's reasoning quality. The section schema is enforced via prompt instruction, not via structured output mode.

---

## Configuration

Additions to `config.py`:

```python
SYNTHESIS_MODEL = "claude-sonnet-4-6"
MAX_INPUT_TOKENS_PER_SOURCE = 30_000   # ~22k words per provider
SYNTHESIS_OUTPUT_DIR = OUTPUTS_DIR / "synthesis"
```

---

## Error Handling

| Condition | Behaviour |
|---|---|
| API failure | Raise `SynthesisError` with provider context — let CLI/caller handle retry |
| All 3 inputs empty | Raise `ValueError` before API call |
| Input exceeds `MAX_INPUT_TOKENS_PER_SOURCE` | Truncate, log warning, set `truncated=True`, continue |
| Output directory missing | Create automatically |

---

## Testing

- **Unit — section schema:** Feed 3 fixture strings (no API), assert output contains all 8 section headers
- **Unit — truncation:** Input over limit gets trimmed, `truncated=True` set
- **Integration:** Real Claude API call, assert valid `SynthesisResult` returned and `.md` written to disk

---

## Boundaries

Module 3 does **not**:
- Call OpenAI, Gemini, or Perplexity (Module 1)
- Validate research inputs (Module 2)
- Check integrity of its own output (Module 4)
