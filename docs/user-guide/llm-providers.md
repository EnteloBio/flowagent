# LLM Providers

FlowAgent works with five LLM providers behind a common interface
(`flowagent.core.providers`). Switch providers by setting two environment
variables — no code changes required.

## Supported providers

| Provider | Set `LLM_PROVIDER=` | Auth env var | Examples of `LLM_MODEL` |
|---|---|---|---|
| OpenAI | `openai` | `OPENAI_API_KEY` | `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna` |
| Anthropic Claude | `anthropic` | `ANTHROPIC_API_KEY` | `claude-fable-5-2`, `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5` |
| Google Gemini | `google` | `GOOGLE_API_KEY` | `gemini-4-carbon`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-3.8-flash` |
| Ollama (local) | `ollama` | none | `llama3.1:70b`, `qwen2.5:32b`, `mistral` |
| AWS Bedrock | `bedrock` | AWS credential chain + `AWS_REGION` | `deepseek.v3.2`, `zai.glm-5`, `qwen.qwen3-32b-v1:0` |

The provider is auto-detected from `LLM_MODEL` if you omit
`LLM_PROVIDER` — `gpt-*` → openai, `claude-*` → anthropic, `gemini-*` →
google, Bedrock vendor-prefixed ids (`deepseek.*`, `qwen.*`, `mistral.*`,
…) → bedrock, bare local names (`qwen`, `mistral`, `llama…`) → ollama.
Setting `LLM_PROVIDER` explicitly is recommended.

## Quick configuration

### OpenAI

```bash
export LLM_PROVIDER=openai
export LLM_MODEL=gpt-6.2-sol
export OPENAI_API_KEY=sk-...
# Optional:
export OPENAI_BASE_URL=https://api.openai.com/v1
```

### Anthropic

```bash
export LLM_PROVIDER=anthropic
export LLM_MODEL=claude-sonnet-4-6
export ANTHROPIC_API_KEY=sk-ant-...
```

### Google Gemini

```bash
export LLM_PROVIDER=google
export LLM_MODEL=gemini-3.8-flash
export GOOGLE_API_KEY=...
```

### Ollama (local, free, no API key)

```bash
# Start Ollama: https://ollama.com/download
ollama pull llama3.1:70b

export LLM_PROVIDER=ollama
export LLM_MODEL=llama3.1:70b
export LLM_BASE_URL=http://localhost:11434
```

## Persisting via `.env`

The repo root supports a `.env` file (auto-loaded). Copy
[`.env.example`](https://github.com/cribbslab/flowagent/blob/main/.env.example)
and edit:

```bash
cp .env.example .env
$EDITOR .env
```

## How FlowAgent uses LLM calls

A typical run makes 2–6 LLM calls:

| Call | Purpose | Tokens (typical) |
|---|---|---|
| `extract_input_files` | Identify FASTQ / BAM patterns from the prompt | small |
| `detect_workflow_type` | Classify as rna_seq_kallisto / chip_seq / etc. | small |
| `generate_workflow_plan` | The main planning call (returns full DAG) | medium |
| `suggest_resources` | Per-step CPU/memory recommendations (unknown tools only) | small |
| `_attempt_error_recovery` | Only on failure — diagnose + fix command | medium |
| `analyze_workflow` | Optional post-run analysis report | medium |

The planning call uses **structured output** (JSON-schema) where the
provider supports it (OpenAI, Anthropic, Google) for reliable parsing,
falling back to plain chat + repair logic for Ollama.

## Provider-specific notes

### OpenAI structured output

Uses `response_format={"type": "json_schema", "strict": true}` —
`WorkflowPlanSchema` is automatically converted by
`flowagent.core.schemas.to_json_schema()`. Failures fall back through
plain chat with prompt repair.

**Model strings:** use the API slug exactly as OpenAI lists it
(`gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna`, ...). Unknown models fail
loudly (no silent fallback).

**GPT-5 and later are reasoning models.** FlowAgent omits `temperature`
for them (GPT-6 rejects any custom value) and sends
`reasoning_effort=low` unless overridden. GPT-6 models only accept
function tools through the Responses API, so the agent loop's tool calls
are routed to `v1/responses` for them automatically; `-pro` models use
the Responses API for everything.

### Anthropic tool use

Uses Anthropic's tool-call API for both planning and the agent loop.
Retries on `rate_limit_error` with exponential back-off.

**Claude 5 (Fable, Opus 5.x, Sonnet 5.x, Haiku 5.5)** thinks before
answering by default, rejects a custom `temperature`, and (on Fable
5.1/5.2, Opus 5.5 and Sonnet 5.5) rejects a forced `tool_choice`.
FlowAgent therefore omits `temperature`, raises the default `max_tokens`
to 16,000 so thinking does not crowd out the answer, and requests
structured output through `output_config.format` instead of a forced
tool. Fable models also need 30-day data retention enabled on the
organization. Claude 4.x models keep the previous behaviour.

### Google Gemini

```bash
export LLM_PROVIDER=google
export LLM_MODEL=gemini-3.8-flash
export GOOGLE_API_KEY=...
```

### Ollama (local, free, no API key)

```bash
# Start Ollama: https://ollama.com/download
ollama pull llama3.1:70b

export LLM_PROVIDER=ollama
export LLM_MODEL=llama3.1:70b
export LLM_BASE_URL=http://localhost:11434
```

## Persisting via `.env`

The repo root supports a `.env` file (auto-loaded). Copy
[`.env.example`](https://github.com/cribbslab/flowagent/blob/main/.env.example)
and edit:

```bash
cp .env.example .env
$EDITOR .env
```

## How FlowAgent uses LLM calls

A typical run makes 2–6 LLM calls:

| Call | Purpose | Tokens (typical) |
|---|---|---|
| `extract_input_files` | Identify FASTQ / BAM patterns from the prompt | small |
| `detect_workflow_type` | Classify as rna_seq_kallisto / chip_seq / etc. | small |
| `generate_workflow_plan` | The main planning call (returns full DAG) | medium |
| `suggest_resources` | Per-step CPU/memory recommendations (unknown tools only) | small |
| `_attempt_error_recovery` | Only on failure — diagnose + fix command | medium |
| `analyze_workflow` | Optional post-run analysis report | medium |

The planning call uses **structured output** (JSON-schema) where the
provider supports it (OpenAI, Anthropic, Google) for reliable parsing,
falling back to plain chat + repair logic for Ollama.

## Provider-specific notes

### OpenAI structured output

Uses `response_format={"type": "json_schema", "strict": true}` —
`WorkflowPlanSchema` is automatically converted by
`flowagent.core.schemas.to_json_schema()`. Failures fall back through
plain chat with prompt repair.

**Model strings:** use the API slug exactly as OpenAI lists it
(`gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna`, ...). Unknown models fail
loudly (no silent fallback).

**GPT-5 and later are reasoning models.** FlowAgent omits `temperature`
for them (GPT-6 rejects any custom value) and sends
`reasoning_effort=low` unless overridden. GPT-6 models only accept
function tools through the Responses API, so the agent loop's tool calls
are routed to `v1/responses` for them automatically; `-pro` models use
the Responses API for everything.

### Anthropic tool use

Uses Anthropic's tool-call API for both planning and the agent loop.
Retries on `rate_limit_error` with exponential back-off.

### Google Gemini

Uses Gemini's `responseSchema` for JSON output (schema keywords Gemini
does not accept, such as `additionalProperties`, are stripped first).

**Model strings:** use current names (`gemini-4-carbon`,
`gemini-4-hydrogen`, `gemini-3.8-flash`, `gemini-3.5-flash-lite`). Google
silently re-points some retired ids to a newer model: `gemini-2.5-pro`
and `gemini-3.7-flash` now answer as `gemini-3.8-flash`,
`gemini-2.5-flash` as `gemini-3.5-flash-lite`, and `gemini-3.5-flash` as
`gemini-3.6-flash`. Do not benchmark under those ids. Gemini 3.6 and
later ignore a custom `temperature`, so FlowAgent does not send one.
To list models your key can access:

```bash
curl "https://generativelanguage.googleapis.com/v1beta/models?key=$GOOGLE_API_KEY" \
  | python -m json.tool | grep '"name"'
```

### Ollama

Treats the local model as OpenAI-compatible. Works best with capable
instruction-tuned models (`llama3.1:70b`, `qwen2.5:32b`); smaller models
struggle with the structured output requirement and frequently need the
repair-fallback path. Set a longer timeout with
`LLM_TIMEOUT_SECONDS=600` for first-time loading.

### AWS Bedrock

Install the optional dependency and configure the standard AWS credential
chain (environment keys, `AWS_PROFILE`, or an IAM role):

```bash
pip install 'flowagent[bedrock]'

export LLM_PROVIDER=bedrock
export LLM_MODEL=deepseek.v3.2          # Bedrock Runtime modelId
export AWS_REGION=us-east-1
# Optional:
# export AWS_PROFILE=default
```

Bedrock uses the **Converse** / **ConverseStream** APIs. Structured
planning prefers a forced schema tool (same pattern as Anthropic) and
falls back to a JSON-only chat prompt when a model rejects tool use.
Multi-turn agent tool calls are translated to Bedrock `toolUse` /
`toolResult` blocks.

**Model strings:** prefer the exact Bedrock foundation-model ids
(`deepseek.v3.2`, `zai.glm-5`, `qwen.qwen3-coder-480b-a35b-v1:0`, …).
Benchmark registry labels use a `bedrock-…` prefix with `api_id` set to
the Bedrock id — see `benchmarks/config/models.yaml`. Before a costly
sweep, run the read-only preflight:

```bash
python benchmarks/bedrock_preflight.py
python benchmarks/bedrock_preflight.py --models bedrock-deepseek-v3.2,bedrock-glm-5
```

Cohere Embed / Rerank models are **not** wired as chat providers; they
need a separate retrieval harness.

## Fallback model

If the primary model fails (rate limit, model-not-found), FlowAgent
retries once with `LLM_FALLBACK_MODEL`:

```bash
LLM_PROVIDER=openai
LLM_MODEL=gpt-6.2-sol
LLM_FALLBACK_MODEL=gpt-6-luna
```

Set the fallback to a cheaper / more available model in the same
provider family.

## Cost guidance

Approximate cost per FlowAgent run (one RNA-seq pipeline, no recovery):

| Model | Prompt tokens | Completion tokens | Estimated cost |
|---|---|---|---|
| `gpt-6.2-sol` | ~5,000 | ~3,000 | ~$0.04 |
| `gpt-6-luna` | ~5,000 | ~3,000 | ~$0.002 |
| `claude-sonnet-5-5` | ~5,000 | ~3,000 | ~$0.04 |
| `gemini-3.8-flash` | ~5,000 | ~3,000 | ~$0.015 |
| `ollama/llama3.1:70b` | n/a | n/a | $0 (local) |

Each error-recovery attempt adds ~$0.01–0.02 with GPT-4.1.

## Choosing a model for benchmarking

For paper-grade reproducibility we recommend pinning **exact model
strings with version dates** in `benchmarks/config/models.yaml`. Model
behaviour changes silently between major releases — always record the
date your benchmark ran. See [Benchmarking](../benchmarking.md).
