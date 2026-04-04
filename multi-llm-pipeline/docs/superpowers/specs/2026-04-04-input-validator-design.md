# Input Validator Design — Module 2
**Date:** 2026-04-04  
**Status:** Approved  
**Module:** `modules/output_validator.py`

---

## Context

Module 2 sits between Module 1 (Research Runner) and Module 3 (Synthesis Engine). Module 1 saves raw deep research reports from OpenAI, Gemini, and Perplexity to disk as Markdown files with YAML frontmatter. Module 2 reads those files, validates them in two phases, and produces clean `ResearchOutput` objects for Module 3. Any failure hard-stops the pipeline with a specific alert.

Note: an earlier `validator.py` was built to validate user-facing pipeline inputs (query string, model names, stream label). That module remains as-is. This spec covers the research output validator — a distinct responsibility.

---

## Architecture & Data Flow

```
InputValidator.validate(stream: str) -> list[ResearchOutput]

Reads:    outputs/raw/{stream}/openai.md
          outputs/raw/{stream}/gemini.md
          outputs/raw/{stream}/perplexity.md

Produces: list[ResearchOutput]  — 3 clean objects for Module 3
```

### Flow

1. For each provider (`openai`, `gemini`, `perplexity`) — read and parse the `.md` file
2. **Phase 1 (heuristics, no API):** schema check → length check → refusal detection
3. If all 3 pass Phase 1 → **Phase 2 (Claude relevance check, one API call)**
4. If all 3 pass Phase 2 → return `list[ResearchOutput]`
5. Any failure at any phase → raise `ValidationError` immediately (hard stop)

---

## Frontmatter Contract

Every file written by Module 1 must include this YAML frontmatter. Module 2 validates all six fields:

```yaml
---
provider: openai          # required — one of: openai | gemini | perplexity
query: "..."              # required — non-empty string
stream: "..."             # required — filesystem-safe label
retrieved_at: "..."       # required — ISO 8601 datetime string
model: o3-deep-research   # required — non-empty string
token_count: 4521         # required — integer > 0
---
```

This frontmatter schema is the contract between Module 1 and Module 2.

---

## Validation Phases

### Phase 1 — Heuristics (no API)

Run heuristics on **all 3 providers first**, collect all failures, then raise a single `ValidationError` listing every broken provider. This gives complete feedback in one go rather than failing on the first bad provider and hiding the others.

| Check | Pass condition | Failure message |
|---|---|---|
| File exists | `outputs/raw/{stream}/{provider}.md` is present | `"No output file found for {provider}"` |
| Frontmatter parseable | Valid YAML, no parse error | `"Malformed frontmatter in {provider} output"` |
| Schema complete | All 6 required fields present and non-empty | `"Missing field '{field}' in {provider} frontmatter"` |
| token_count valid | Integer > 0 | `"Invalid token_count in {provider} frontmatter"` |
| Content length | Body ≥ 500 characters | `"Response from {provider} too short ({n} chars) — likely incomplete"` |
| Refusal detection | Body does not match refusal patterns | `"Response from {provider} appears to be a refusal or error"` |

**Refusal patterns** (case-insensitive, checked against first 300 chars of body):
- `"i cannot"`
- `"i'm unable"`
- `"i am unable"`
- `"error:"`
- `"i don't have access"`
- `"as an ai"`

### Phase 2 — Claude Relevance Check (one API call)

Triggered only if all 3 providers pass Phase 1.

Sends the query and first `RELEVANCE_CHECK_EXCERPT_LENGTH` characters of each report body to Claude:

```
Given the query: "{query}"

For each source below, answer YES or NO: is this response substantively about the query?
If NO, give a one-sentence reason.

Respond in exactly this format:
openai: YES
gemini: NO — <one sentence reason>
perplexity: YES

SOURCE openai: {excerpt}
SOURCE gemini: {excerpt}
SOURCE perplexity: {excerpt}
```

Parse the response line by line. Any `NO` verdict → raise `ValidationError` with provider name and Claude's reason.

---

## Data Structures

```python
@dataclass
class ProviderFailure:
    provider: str   # "openai" | "gemini" | "perplexity"
    phase: str      # "heuristics" | "relevance"
    reason: str


class ValidationError(Exception):
    """Raised when one or more research outputs fail validation.
    
    Attributes:
        failures: list of ProviderFailure — all providers that failed,
                  collected in a single pass so the user gets complete feedback
    """
    def __init__(self, failures: list[ProviderFailure]) -> None:
        self.failures = failures
        lines = [f"[{f.phase}] {f.provider}: {f.reason}" for f in failures]
        super().__init__("Validation failed:\n" + "\n".join(lines))
```

On success, `validate()` returns `list[ResearchOutput]` — the same dataclass defined in `modules/runner.py` and consumed by `modules/synthesizer.py`.

---

## Configuration

Additions to `config.py`:

```python
MIN_RESEARCH_CONTENT_LENGTH = 500          # minimum body chars per provider
RELEVANCE_CHECK_EXCERPT_LENGTH = 1_000     # chars sent to Claude per provider
RAW_OUTPUT_DIR = OUTPUTS_DIR / "raw"
```

---

## Error Handling

All failures raise `ValidationError` immediately. No partial results. No silent skips. The CLI (Module 6) catches `ValidationError` and prints a formatted alert to the user identifying the provider, phase, and reason.

---

## Testing

- **Unit — file missing:** `ValidationError` raised with correct provider and phase `"heuristics"`
- **Unit — malformed frontmatter:** `ValidationError` raised with reason containing `"frontmatter"`
- **Unit — missing schema field:** `ValidationError` raised per missing field
- **Unit — token_count invalid:** `ValidationError` raised
- **Unit — content too short:** `ValidationError` raised with char count in message
- **Unit — refusal detected:** `ValidationError` raised for each refusal pattern
- **Unit — all heuristics pass:** returns parsed frontmatter + body correctly as `ResearchOutput`
- **Integration — relevance check passes:** on-topic content returns 3 `ResearchOutput` objects
- **Integration — relevance check fails:** off-topic content raises `ValidationError` with Claude's reason

---

## Boundaries

Module 2 does **not**:
- Call OpenAI, Gemini, or Perplexity (Module 1)
- Write any files — read only
- Synthesize outputs (Module 3)
- Validate user-facing pipeline inputs (existing `validator.py`)
