# Competitive Intelligence and Market Gap Agent

An evidence-first LangGraph agent that researches a target company and four competitors, preserves
conflicting opinions, identifies domain pain points, and generates a traceable competitive brief.

The primary sample follows the assignment's required seeded mode. An additional stretch mode accepts
only a company name and discovers evidence-backed competitors.

## What the agent produces

- `outputs/competitive_brief.md`: readable competitive landscape, comparison, pain points and gaps.
- `outputs/evidence.json`: every retained claim, quote, source URL, platform and affected company.
- `data/evidence.db`: normalized source documents, kept outside Git.

Crawl4AI's cache/database and Playwright browser are redirected under `data/`; no crawler state is
written to the repository or included in the submission.

No claim is written to either report unless deterministic code finds its quote in the stored source.

## Architecture

```mermaid
flowchart TD
    A[Input] --> B[Validate and deduplicate seeds]
    B --> C[Enrich target from public evidence]
    C --> D{Enough competitors?}
    D -- No --> E[Discover and rank candidates]
    D -- Yes --> F[Prepare research jobs]
    E --> F
    F --> G[Parallel company research workers]
    G --> H[Reddit JSON]
    G --> I[Hacker News public API]
    G --> P[Crawl4AI web collection]
    H --> J[Normalize and deduplicate]
    I --> J
    P --> J
    J --> K[Baseline structured claim extraction]
    K --> Q[Assess evidence coverage]
    Q --> R{Choose bounded next action}
    R -- Search Reddit, HN, or web --> G
    R -- Finish --> L[Verify quote and URL]
    L --> M[Merge claims and preserve conflicts]
    M --> N[Build qualitative comparison]
    N --> S[Grounded VP-level strategy synthesis]
    S --> V[Validate every claim reference]
    V --> O[Generate executive Markdown and audit JSON]
```

The supervisor stores IDs and structured objects, not entire pages in an LLM message history. Each
worker receives one company, performs baseline collection, then runs at most two planner-action-observation
rounds to fill the most valuable evidence gap. Documents reach the model in batches of at most ten, with
each document truncated to a configured bound.

## Requirements

- Python 3.11+
- An API key for Gemini, OpenAI, Anthropic, or another LangChain-supported provider
- Chromium installed through Crawl4AI/Playwright

## Installation

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,google]"
crawl4ai-setup
crawl4ai-doctor
```

The command above installs the default Gemini integration. Substitute `openai` or `anthropic`, or install
every bundled provider integration with `python -m pip install -e ".[dev,all-models]"`.

Copy `.env.example` to `.env` and configure one provider:

```env
# Gemini
LLM_PROVIDER=google_genai
LLM_MODEL=gemini-3.1-flash-lite
GOOGLE_API_KEY=replace_with_your_key
LLM_REQUESTS_PER_MINUTE=10
```

Equivalent OpenAI and Anthropic configurations are:

```env
# OpenAI (install with .[dev,openai])
LLM_PROVIDER=openai
LLM_MODEL=gpt-5-mini
OPENAI_API_KEY=replace_with_your_key

# Anthropic (install with .[dev,anthropic])
LLM_PROVIDER=anthropic
LLM_MODEL=claude-sonnet-4-6
ANTHROPIC_API_KEY=replace_with_your_key
```

Use a model identifier enabled for your provider account. Only one provider configuration is needed for
each run.

`.env` is ignored by Git. Never put a real key in input JSON, logs, screenshots, commits, or demo
recordings. The CLI loads `.env` automatically before initializing the configured provider. An explicit
environment variable already set by the calling process takes precedence over the value in `.env`.

The CLI prints concise live progress for graph routing, competitor discovery, parallel company
research, evidence counts, reasoning actions, synthesis and output paths. Progress logs never include
API keys, raw scraped content, full prompts, model responses or private chain-of-thought.

Reddit's anonymous JSON endpoint is attempted because that is what the assignment requests. Reddit
deprecated unauthenticated JSON access in May 2026; when it returns a network-security block, the agent
records the failure and continues without bypassing access controls or fabricating Reddit evidence.
The no-auth Hacker News Algolia API supplies an independent community source when available.

This behavior follows Reddit's own notices: the
[May 2026 platform update](https://www.reddit.com/r/modnews/comments/1tq9vxo/protecting_communities_from_scrapers_and_platform/)
deprecated unauthenticated JSON access, and the
[Data API Wiki](https://support.reddithelp.com/hc/en-us/articles/16160319875092-Reddit-Data-API-Wiki)
now directs API clients to OAuth. This take-home does not silently create credentials or claim approved
commercial access on the reviewer's behalf.

## Run

Required seeded mode:

```powershell
python -m market_gap_agent --input sample_input.json
```

Faster bounded run for iteration or a live demo:

```powershell
python -m market_gap_agent --input sample_input.json --mode fast
```

`standard` is the default and uses twelve destination pages plus two reasoning rounds.
`fast` keeps all grounding, citation, competitor-count, and failure safeguards, but uses five
destination pages, one reasoning round, smaller community result sets, a 15-second browser timeout,
and a 30-second model timeout without retries.

Measured local runs on the Gemini free tier took approximately three minutes for cached seeded
`fast` mode and five to eight minutes for typical `standard` runs. Network latency, blocked pages,
free-tier rate limits, and uncached browser work can increase these times.

Optional name-only discovery mode:

```powershell
python -m market_gap_agent --input sample_input_discovery.json
```

The seeded sample intentionally includes exactly four competitors because the assignment requires a
minimum of four, despite describing the accepted input as a list of three to five.

## Model-provider configuration

The model boundary uses LangChain's `init_chat_model`; graph and analysis code never import a
provider-specific class. Provider integrations are isolated as installation extras:

| Provider | Install extra | `LLM_PROVIDER` | Credential |
|---|---|---|---|
| Google Gemini | `google` | `google_genai` | `GOOGLE_API_KEY` |
| OpenAI | `openai` | `openai` | `OPENAI_API_KEY` |
| Anthropic | `anthropic` | `anthropic` | `ANTHROPIC_API_KEY` |

Change `LLM_PROVIDER`, `LLM_MODEL`, and the provider's standard environment variable to switch
providers; the graph, prompts, evidence validation, and report pipeline remain unchanged. All semantic
calls use Pydantic structured output, so the selected model must support structured output.

### Provider test status

| Provider | Validation level | Status |
|---|---|---|
| Google Gemini (`google_genai`) | Live end-to-end runs with `gemini-3.1-flash-lite`, including seeded competitors, name-only discovery, duplicate inputs and fast mode | Tested |
| OpenAI (`openai`) | Dependency resolution and mocked provider-selection test | Not live-tested; no OpenAI key was used |
| Anthropic (`anthropic`) | Dependency resolution and mocked provider-selection test | Not live-tested; no Anthropic key was used |

The committed `outputs/competitive_brief.md` and `outputs/evidence.json` were produced by a live Gemini
run and passed the deterministic grounding audit. The offline provider test proves that the configured
provider and model reach LangChain's generic `init_chat_model` boundary. It does not claim successful
authentication, structured-output compatibility or end-to-end behavior for an untested provider/model
combination. Users selecting OpenAI or Anthropic should run the test suite and one audited sample run
with their chosen model before production use. No API keys are committed.

## Source ingestion, step by step

For the target and each competitor, a parallel research worker:

1. Calls Reddit's public search listing JSON endpoint with a descriptive user agent.
2. Queries the public, no-auth Hacker News Algolia API for attributable community comments.
3. Uses Crawl4AI's Playwright-backed browser to collect official pages and Bing public search results.
4. For targeted searches, uses DuckDuckGo's public HTML results as a secondary URL-discovery path when
   Bing does not expose relevant links; destination pages are still collected through Playwright.
5. Decodes search redirects, ranks result relevance, and follows up to twelve destination pages per
   company, with no more than three pages per domain; a targeted reasoning action may follow five
   additional pages.
6. Attempts public G2/Capterra result pages when discovered, but skips and logs login, CAPTCHA, or anti-bot blocks.
7. Records URL, platform, publication date when available, retrieval time, query and external ID.
8. Canonicalizes URLs, removes tracking parameters and normalizes whitespace/case.
9. Deduplicates by external ID, canonical URL, content hash and near-identical text.
10. Stores normalized documents in SQLite before any model analysis.
11. Sends bounded document batches to the configured model using a strict claim schema.
12. Rejects evidence if the document ID is unknown, URL differs, or quote is absent from source text.

If a source is blocked, rate-limited, empty or unreachable, the worker records a structured failure and
continues with other sources. It never generates substitute evidence.
CAPTCHA and human-verification pages are detected and classified as blocked rather than being admitted
as evidence.

## Bounded research-agent reasoning

After baseline collection and claim extraction, each company worker computes a structured coverage
summary: present/missing comparison dimensions, sentiments, platforms, community coverage, and whether
negative evidence exists. A Gemini planner then chooses exactly one whitelisted action:

```text
search_reddit | search_hacker_news | search_web | finish_research
```

The selected source tool executes a company-specific query, its documents and failures become an
observation, new documents pass through claim extraction and deterministic grounding, and the agent may
plan once more. Blocked or rate-limited platforms are removed from the allowed action set. A tool may be
used again for a different evidence goal, while an identical action/query pair is stopped as a duplicate.
Planner queries are normalized by code: Hacker News/Reddit receive short source-native queries, while web
queries targeting Reddit or LinkedIn are rewritten. Public G2/Capterra pages are allowed and handled using
the same no-bypass failure policy as other sites. `MAX_RESEARCH_ROUNDS=2` prevents
open-ended loops. The JSON output records only concise goals, reason summaries, actions, queries, and
observations - never private chain-of-thought.

If model extraction retains no claim for a company but an official document explicitly names the
company and describes its product, deterministic code emits one neutral positioning record using that
exact source line. It does not infer a feature or sentiment; this prevents an analyzed competitor from
silently disappearing because of structured-output variability.

## Competitor validation and discovery

Duplicate seeds and seeds matching the target are flagged and skipped. If fewer than the desired number
remain, the discovery branch runs a dedicated public search for competitors, alternatives and comparisons,
then extracts only companies explicitly described that way in collected pages. Candidates require an exact
supporting quote and are ranked by the equal average of category similarity, target-user similarity,
capability overlap and relationship directness. Integrations, customers, parent companies and generic
categories are excluded by the structured extraction contract.

Name-only discovery depends on public search availability. If the target is ambiguous or fewer than four
grounded candidates can be found, the run fails transparently and asks for a description or seeds rather
than using model memory.

## Claim and pain-point grounding

The model proposes claims, but deterministic validation controls admission. Claims with no verified quote
and URL are discarded. Similar claims with the same company, dimension and sentiment are merged while all
independent evidence is retained.

Negative and mixed claims are clustered by comparison dimension. A pain point is labelled `domain_wide`
only when evidence concerns at least two companies; otherwise it remains `company_specific`. Reports say
"no collected evidence" rather than claiming an unobserved feature is absent.

After grounding, deterministic code builds a substantive matrix from the actual positioning, capability,
commercial, user/service and concern claims for each company. Evidence counts are shown later in a separate
coverage table rather than being presented as the competitive conclusion. The final model call produces an
answer-first executive thesis, findings, opportunities, and 30/60/90-day actions. Every strategic item must
cite an existing claim ID; invalid references and their conclusions are removed before reporting. The
evidence appendix retains the exact quotes and source links behind compact Markdown references such as `C1`.

## Conflicting viewpoints

Positive and negative claims are never deduplicated into one conclusion. Claims concerning the same
company and dimension are stored separately and linked by a `Conflict` record. The Markdown report lists
both claim IDs and their attributed quotes.

## LinkedIn access restriction

LinkedIn is deliberately not scraped. It restricts automated access and has no suitable open API for this
task. The implementation uses official company/product pages, public search results, Hacker News and
Reddit as the assignment's permitted substitution. Blocked sources are logged, not bypassed with stealth
or fabricated content.

## Tests

```powershell
pytest -q
```

Audit a completed run against the stored source documents:

```powershell
python -m market_gap_agent.audit --output-dir outputs --data-dir data
```

The audit exits non-zero if a quote is missing from its stored document, a source URL differs,
a company has no grounded claim, a strategy cites an unknown claim, the comparison is incomplete,
a restricted web query appears, or the Markdown contains missing sections, raw anchors, or encoding
artifacts.

The offline test suite covers the three required behaviors:

1. A blocked source is logged while another source continues successfully.
2. Duplicate documents and semantically equivalent claims merge without losing source references.
3. Opposing opinions about the same company and dimension remain separate and become a conflict.

It also tests successful Reddit/Hacker News parsing, Bing redirect decoding, public review-page policy,
the evidence firewall, substantive comparison rendering, strategic-reference validation, clean Markdown
references, text-encoding repair, name-only competitor discovery and insufficient-candidate failure,
answer-first report structure, blocked-source fallback reasoning, and reasoning-round limits.
The current offline suite contains fifty-three passing tests, including provider-selection cases for
Gemini, OpenAI and Anthropic, `.env` credential loading and process-environment precedence, and
clean-clone Playwright browser-path behavior plus progress-log formatting.

## Operational safeguards

- Browser and LLM concurrency are bounded.
- A shared model rate limiter prevents parallel workers from exceeding free-tier request quotas.
- Research actions are restricted to a whitelist and a two-round budget per company.
- Browser/HTTP calls use a 20-second timeout. Model calls use a 45-second timeout with one retry;
  company-level failures are logged and isolated instead of aborting all parallel workers.
- Successful browser results and normalized documents are cached.
- Raw content is not accumulated in supervisor messages.
- API keys are read only from environment variables.
- Source failures appear in the report and JSON output.

## Limitation

Public Reddit/Hacker News discussions and company-controlled pages are not representative of the entire
customer population. Search ranking, source blocking and marketing bias can affect which claims are
discoverable. The deterministic report accurately describes the collected dataset, not universal market
truth.

## Improvement with more time

Add authenticated review-platform connectors and evaluate extraction, deduplication and pain-point
clustering against a manually labelled benchmark. This would quantify precision and recall instead of
relying only on schema and grounding checks.

## Suggested two-minute demo

1. Show `sample_input.json` and run the CLI.
2. Show source-failure logging without a crash.
3. Open one claim in `evidence.json`; follow its exact quote and URL.
4. Show a conflict and a domain-wide pain point in `competitive_brief.md`.
5. Show the fifty-three passing offline tests.
6. Briefly show the conditional name-only discovery branch as the stretch feature.
