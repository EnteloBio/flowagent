# Changelog

All notable changes to FlowAgent are documented here. The format is based
on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- **GEO planning path**: a request that asks for raw reads to be processed
  ("starting from the public SRA … to a per-gene count matrix") now downloads
  the reads; "count matrix" and "metadata" select the deposited
  supplementary files only when nothing in the prompt asks for processing.
  The STAR branch takes its genome from the assembly named in the prompt or
  the organism GEO records for the accession, and fails at planning time
  rather than emitting an index step on a `reference.fa` that nothing
  produces.
- **Planning scorer**: commands inside an inline shell script
  (`xargs -I{} sh -c 'prefetch {} && fasterq-dump {}'`) are read like any
  other command, so tools run that way are credited; shell keywords,
  builtins and variables are never counted. Rescoring the December runs
  changes one raw-model plan out of 1,200 (raw baseline 167 → 168 of 300).
- **Planning without local files**: the download-inference prompts now
  instruct `curl -fSL -o` (with `-C -` for resumable transfers) instead of
  `wget`, matching the main planner; `wget` is absent on macOS. A GEO
  kallisto request that names no assembly now uses the current assembly for
  the organism GEO records for the accession instead of refusing to plan.
- **Planning scorer**: an unquoted newline now ends a command (multi-line
  step scripts hid tools such as `salmon index` from the tool check), and
  the `geo_download_and_` prefix FlowAgent adds to a workflow type is
  ignored when comparing types. Rescoring the December routing runs with
  these changes alters no result.
- **No template recipe unless a tool is named** (new planner default).
  `FLOWAGENT_TEMPLATE_MODE` now defaults to `open`: when a request names a
  compatible tool the matching workflow template is used as before; when it
  names none, no recipe is shown and the model chooses tools from the data
  type and goal. Showing the recipe "as a default" (`auto`, the short-lived
  interim default) still drew kallisto plans for requests needing
  strand-aware gene counts. `strict` restores the pre-revision behaviour. On
  the 25 tool-inference prompts across four models this scored 76.7%
  (`auto` 71.3%, raw model 55.7%, `strict` 45.0%).
- **Planning benchmarks: input files match each prompt.** Every prompt now
  declares its input-file names in `benchmarks/corpus/prompt_inputs.yaml`
  and all lanes (FlowAgent, comparator agents, raw models) receive the same
  list. Previously FlowAgent was told about one RNA-seq pair
  (`HBR_Rep1_R1/R2.fastq.gz`) for every assay and the comparators were told
  nothing; models planned QC on that pair and stopped on ChIP-seq,
  tumour/normal and GEO requests. Results from before this change are not
  comparable with results after it.
- **Interpretation benchmark corrected** (reviewer-driven). Large inputs are
  no longer cut to their first 24,000 characters: each gets whole-file
  statistics (differential-expression tables now included), the rows for
  identifiers named in the dataset's questions, and an evenly spaced row
  sample; the exact context and its coverage are saved with each run.
  Answer options that YAML read as numbers (`1:7` loaded as 67) are quoted
  and the runner validates the question file before starting. All questions
  share one instruction set. Open-ended answers are graded by judges from
  providers other than the answering model's (default one judge per
  provider) and the scores averaged, with agreement recorded. Results are
  summarised by evidence class. `--context-mode head --char-budget 24000
  --instructions per_class` reproduces the earlier behaviour.
- **Planning scorer**: tools are recognised by their real entry points
  (`configManta.py` for Manta, `mapper.pl`/`quantifier.pl` for miRDeep2, and
  others), and the command validator's samtools, bcftools and kallisto
  subcommand lists are complete.
- **Recovery benchmark made stricter** (reviewer-driven):
  `WorkflowManager._attempt_error_recovery` now returns a structured result
  for every outcome, including exhausted attempts and LLM errors (previously
  `None`), with a `recovery_history` of each fix tried. The benchmark records
  attempted repairs separately from silent failures, fingerprints input data
  before and after recovery, and validates recovered outputs
  (`recovered_valid`, `output_valid`, `inputs_modified`). Unrecoverable-tier
  faults now run the real tools (FastQC, samtools, bcftools) with declared
  outputs; three were added (`truncated_bam`, `truncated_vcf`,
  `empty_reference_fasta`) and `paired_single_mismatch` moved to the hard
  tier with a real kallisto index. Catalogue: 31 faults (15 easy, 10 hard,
  6 unrecoverable). Every step states that there is no network access and no
  second copy of the inputs.
- **Model registry refreshed (2026-12-04)** against each provider's
  model-listing endpoint, deprecations page and price list. Added GPT-5.6
  (Sol/Terra/Luna), GPT-6, GPT-6.1 and GPT-6.2; Claude Fable 5/5.1/5.2,
  Opus 5/5.5, Sonnet 5/5.5 and Haiku 5.5; Gemini 3.5 Flash-Lite, 3.6 Flash,
  3.8 Flash and Gemini 4 Carbon/Neon/Hydrogen. Entries now carry
  `released` / `shutdown` dates.
- **Request rules for the new generations**: no custom `temperature` for
  GPT-5+, Claude Opus 4.7+ / Claude 5, or Gemini 3.6+; GPT-6 function
  tools go through the Responses API; Claude 5 structured output uses
  `output_config.format` and a larger default `max_tokens`; Gemini schemas
  are stripped of `additionalProperties`.
- **AWS Bedrock LLM provider** (`flowagent.core.providers.bedrock_provider`):
  Converse / ConverseStream with structured JSON (forced tool + fallback),
  multi-turn tool use, streaming, retries, and AWS credential-chain auth.
  Install with `pip install 'flowagent[bedrock]'`; set `LLM_PROVIDER=bedrock`
  and `AWS_REGION`. Benchmark registry entries and
  `benchmarks/bedrock_preflight.py` included for open-model sweeps.
- **LLM-driven error recovery loop** (`WorkflowManager._attempt_error_recovery`)
  with up to 3 retry attempts per failing step. Wired into both the
  sequential execution path and the DAG-parallel path via a new
  `recovery_fn` callback in `WorkflowDAG.execute_parallel`.
- **Pipeline-format error recovery**: when `--pipeline-format
  nextflow|snakemake` runs fail, the entire workflow plan is sent back
  to the LLM, regenerated, and re-executed (up to 3 attempts).
- **Workflow presets** (`flowagent/presets/catalog.py`):
  `rnaseq-kallisto`, `rnaseq-star`, `chipseq`, `atacseq` — fully-formed
  plans that bypass the LLM. Use with `--preset <id>`.
- **Six execution backends** unified under
  `flowagent.core.executor_factory.ExecutorFactory`: `local`, `cgat`,
  `hpc` (SLURM/SGE/TORQUE via DRMAA), `kubernetes`, `nextflow`, `snakemake`.
- **Multi-provider LLM layer** (`flowagent.core.providers`): OpenAI,
  Anthropic Claude, Google Gemini, Ollama, AWS Bedrock. Switch with
  `LLM_PROVIDER` + `LLM_MODEL`; provider auto-detected from model string
  when omitted.
- **Reproducible benchmark suite** under [`benchmarks/`](https://github.com/cribbslab/flowagent/tree/main/benchmarks)
  covering planning correctness (A), error recovery (B), generator
  fidelity (C), and executor coverage (D). See [Benchmarking](benchmarking.md).
- **Live progress display** in the Nextflow + Snakemake executors
  (terminal stdout inheritance with ANSI passthrough; logs preserved
  to `.nextflow.log` / `snakemake.log` for post-mortem).
- **Smart resume** (`flowagent.core.smart_resume`): on `--resume`,
  detects existing outputs per step (tool-specific validators for
  Kallisto, FastQC, MultiQC, BWA, Samtools, etc.) and skips completed
  work without consulting the checkpoint.
- **Workflow manifest** (`<output>/workflow_manifest.json`) emitted on
  every run with git SHA, LLM provider/model, executor, plan, and
  SHA-256 of every output file.

### Changed

- **`wget` → `curl`** in all hardcoded download steps (preset catalogue,
  `pipeline_planner.build_reference_download_steps`, GEO downloader)
  for macOS portability.
- **LLM system prompt** now explicitly forbids `wget` on macOS and
  requires `multiqc -f -n multiqc_report` to avoid output-file
  collisions on re-runs.
- **`_primary_tool()` helper** in both Nextflow and Snakemake generators
  now correctly identifies the primary bioinformatics tool in chained
  commands like `mkdir -p foo && fastqc ...` (was previously routing
  to the `mkdir` / `base` conda env, breaking recovery cascades).
- **`cd '${launchDir}'`** is now single-quoted in generated Nextflow
  processes so paths containing spaces or parentheses don't break bash.
- **Snakemake conda envs** no longer pin exact versions
  (`bioconda::kallisto` instead of `bioconda::kallisto=0.50.1`) to allow
  conda to solve on `osx-arm64` where many bioconda builds lag.
- **Snakemake executor** uses `set -o pipefail` + `tee` so the actual
  snakemake exit code propagates through the log pipe (previously
  always reported success when `tee` succeeded).
- **`flowagent` CLI rebrand** (was `cognomic`); all imports and
  references updated.

### Fixed

- Output collision when `multiqc_report.html` already exists (now
  prompted to use `-f -n multiqc_report`).
- Path-with-spaces (`Mac (3)/...`) breaking unquoted `cd` in generated
  Nextflow processes.
- DAG executor failing fast on first step error before recovery could
  run (added `recovery_fn` parameter).
- Stale conda pin for `kallisto=0.50.1` failing on `osx-arm64`.

### Documentation

- Documentation overhauled to cover all new features:
  [Concepts](user-guide/concepts.md),
  [CLI Reference](user-guide/cli-reference.md),
  [LLM Providers](user-guide/llm-providers.md),
  [Workflow Presets](user-guide/presets.md),
  [Pipeline Generation](user-guide/pipeline-generation.md),
  [Execution Backends](user-guide/executors.md),
  [Error Recovery](user-guide/error-recovery.md),
  [Web Interface](user-guide/web-interface.md),
  [Benchmarking](benchmarking.md).
- HPC docs rewritten to cover all three HPC paths (`--executor hpc`,
  `--executor cgat`, Nextflow with SLURM profile).

---

### Removed

- Models the providers have shut down and for which no benchmark results
  are stored: `o1`, `o3-mini`, `o4-mini`, `gpt-4-turbo`, `gpt-4.1-nano`,
  the never-released `gpt-5.5-mini` placeholder, `claude-opus-4`,
  `claude-sonnet-4`, `claude-sonnet-4-5`, `claude-haiku-3-5`,
  `claude-3-5-sonnet-20241022`, `claude-3-haiku-20240307`,
  `gemini-1.5-pro`, `gemini-1.5-flash`, `gemini-3-flash-preview`,
  `gemini-3.1-flash-lite-preview`, and the Bedrock `jamba-1.5` entries.
  Default models are now `gpt-6.1-terra` (fallback `gpt-6-luna`),
  `claude-sonnet-5-5` and `gemini-3.8-flash`.

## [0.2.0] — 2025

Initial public release under the **FlowAgent** name.

### Added

- Plan-then-execute architecture with `WorkflowManager`.
- Nextflow + Snakemake pipeline generators.
- Local + CGAT-core + HPC + Kubernetes executors.
- Chainlit-based web UI (`flowagent serve`).
- Custom-script integration system.

### Changed

- Renamed project from **Cognomic** to **FlowAgent**.
- All imports and module paths updated from `cognomic.*` to `flowagent.*`.

### Fixed

- Documentation build process.
