# Configuration

## LLM Provider Configuration

FlowAgent supports multiple LLM providers. Set your provider and model in `.env`:

```bash
LLM_PROVIDER=openai           # openai | anthropic | google | ollama | bedrock
LLM_MODEL=gpt-6.2-sol             # Primary model
LLM_FALLBACK_MODEL=gpt-6-luna  # Fallback if primary unavailable
```

### Provider API keys

Set the key matching your chosen provider:

```bash
# OpenAI
OPENAI_API_KEY=sk-...

# Anthropic
ANTHROPIC_API_KEY=sk-ant-...

# Google Gemini
GOOGLE_API_KEY=AIza...

# Ollama (local, no key needed)
LLM_BASE_URL=http://localhost:11434/v1
```

### Recommended models by provider

| Provider | Recommended | Notes |
|----------|------------|-------|
| OpenAI | `gpt-6.1-terra`, `gpt-6.2-sol` | `gpt-6.2-astra` for the hardest analyses; `gpt-6-luna` for lightweight |
| Anthropic | `claude-sonnet-5-5` | `claude-opus-5-5` for complex analysis; `claude-haiku-5-5` for lightweight |
| Google | `gemini-3.8-flash`, `gemini-4-hydrogen` | `gemini-4-carbon` for longer reasoning; `gemini-3.5-flash-lite` for lightweight |
| Ollama | `llama4`, `qwen`, `deepseek` | Runs locally, no API key |

## Example configurations

1. Workflow execution (OpenAI):
   ```bash
   LLM_PROVIDER=openai
   LLM_MODEL=gpt-6.2-sol
   flowagent prompt "Analyze RNA-seq data in my fastq.gz files using Kallisto..."
   ```

2. Report generation (Anthropic):
   ```bash
   LLM_PROVIDER=anthropic
   LLM_MODEL=claude-sonnet-4-6
   flowagent prompt "analyze workflow results" --analysis-dir=results
   ```

3. Local model (Ollama):
   ```bash
   LLM_PROVIDER=ollama
   LLM_MODEL=llama4
   LLM_BASE_URL=http://localhost:11434/v1
   flowagent prompt "Analyze my ChIP-seq data..."
   ```

4. AWS Bedrock (open / partner models):
   ```bash
   pip install 'flowagent[bedrock]'
   LLM_PROVIDER=bedrock
   LLM_MODEL=deepseek.v3.2
   AWS_REGION=us-east-1
   flowagent prompt "RNA-seq with kallisto..."
   ```

You can also override the model for a single run:
```bash
LLM_MODEL=gpt-6-luna flowagent prompt "quick QC check on my fastq files"
```
