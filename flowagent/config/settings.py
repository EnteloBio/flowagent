"""Settings module for FlowAgent."""

import os
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(".env")
if env_path.exists():
    load_dotenv(dotenv_path=env_path)
elif "USER_EXECUTION_DIR" in os.environ:
    user_env_path = Path(os.environ["USER_EXECUTION_DIR"]) / ".env"
    if user_env_path.exists():
        load_dotenv(dotenv_path=user_env_path)
else:
    load_dotenv()

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Settings class for FlowAgent."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8",
        extra="ignore", case_sensitive=False,
    )

    # ── LLM Provider ─────────────────────────────────────────
    LLM_PROVIDER: str = Field(
        "openai",
        description="LLM provider: openai | anthropic | google | ollama | bedrock",
    )
    LLM_MODEL: str = Field("gpt-6.1-terra", description="Primary model")
    LLM_FALLBACK_MODEL: str = Field("gpt-6-luna", description="Fallback model if primary unavailable")
    LLM_BASE_URL: Optional[str] = Field(None, description="Custom endpoint URL (for Ollama/vLLM)")
    # AWS Bedrock (optional; standard boto3 credential chain is preferred)
    AWS_REGION: Optional[str] = Field(
        None,
        description="AWS region for Bedrock (also reads AWS_DEFAULT_REGION)",
    )
    AWS_PROFILE: Optional[str] = Field(
        None,
        description="Optional named AWS profile for Bedrock",
    )
    LLM_DAG_AWARE: bool = Field(
        True,
        description=(
            "When True (default), the planner prompt instructs the LLM that "
            "step dependencies must form a valid DAG and emits a 'dependencies' "
            "field in the structured-output schema. Set to False for the "
            "DAG-blind ablation: the planner asks for a flat ordered list of "
            "steps and does not mention dependencies. Used by benchmarks/bench_ablation.py."
        ),
    )
    LLM_COMPLETENESS_REFLECT: bool = Field(
        True,
        description=(
            "When True (default), after the LLM emits a workflow plan the "
            "planner runs domain-specific structural checks "
            "(flowagent.core.completeness.validate_workflow_completeness): "
            "every align needs an index/download ancestor; every download "
            "must be consumed; analysis steps must feed a report or be "
            "DAG sinks; the graph must be weakly connected with at least "
            "one terminal sink. If checks fail, the planner reflects the "
            "LLM with the failure list and accepts the next draft (up to "
            "LLM_COMPLETENESS_MAX_RETRIES). Inspired by DAG-Plan "
            "(arXiv:2406.09953). Disable to measure the contribution of "
            "reflection in the ablation matrix."
        ),
    )
    LLM_COMPLETENESS_MAX_RETRIES: int = Field(
        2,
        description=(
            "Maximum number of completeness-reflection retries before "
            "accepting the most recent plan as-is. The first attempt does "
            "not count as a retry; with the default of 2 the planner "
            "performs at most 3 LLM calls per plan (initial + 2 retries). "
            "Set to 0 to disable retries while keeping the validation "
            "metric in the score CSV."
        ),
    )

    # Command-level plan validator (todo T0). Runtime reads these via
    # flowagent.core.validator_flags (fresh on every call). Legacy
    # FLOWAGENT_VALIDATOR_ENABLED overrides both when set explicitly.
    FLOWAGENT_VALIDATOR_AUTOFIX: bool = Field(
        True,
        description=(
            "Deterministic in-place command fixes (tool typos, archive "
            "nesting, literal \\\\n escapes) before validation. Default on."
        ),
    )
    FLOWAGENT_VALIDATOR_RETRY: bool = Field(
        False,
        description=(
            "When True, command-validator failures feed back to the LLM "
            "for another plan attempt. Default off (Benchmark K)."
        ),
    )
    FLOWAGENT_TOOL_HINT: str = Field(
        "auto",
        description=(
            "Planner tool hint: 'auto' (default; a binding allowlist only "
            "when the prompt names a compatible tool, otherwise an "
            "advisory non-exhaustive list), 'strict' (always a binding "
            "allowlist; pre-revision behaviour) or 'false'/'off' (no hint; "
            "benchmarks/bench_tool_hint_ablation.py). 'true' means 'auto'. "
            "Read via flowagent.core.tool_hint_flags.tool_hint_mode."
        ),
    )
    FLOWAGENT_TEMPLATE_MODE: str = Field(
        "open",
        description=(
            "How a keyword-matched workflow template is used: 'open' "
            "(default; mandatory when the prompt names a compatible "
            "primary tool, otherwise not shown and the request is planned "
            "as a custom workflow), 'auto' (as 'open', but when no tool is "
            "named the recipe is shown as a default the model may depart "
            "from) or 'strict' (always mandatory; pre-revision behaviour)."
        ),
    )

    OPENAI_API_KEY: Optional[str] = Field(None, description="OpenAI API Key")
    ANTHROPIC_API_KEY: Optional[str] = Field(None, description="Anthropic API Key")
    GOOGLE_API_KEY: Optional[str] = Field(None, description="Google Gemini API Key")

    # Legacy OpenAI settings (backwards compatibility)
    OPENAI_BASE_URL: str = "https://api.openai.com/v1"
    OPENAI_MODEL: str = Field("gpt-6.1-terra", description="Legacy: prefer LLM_MODEL")
    OPENAI_FALLBACK_MODEL: str = Field("gpt-6-luna", description="Legacy: prefer LLM_FALLBACK_MODEL")

    @field_validator("OPENAI_API_KEY")
    def validate_openai_key(cls, v):
        if not v:
            v = os.getenv("OPENAI_API_KEY")
        if not v:
            logger.warning(
                "No OPENAI_API_KEY found. Set it in .env or environment variables."
            )
        return v

    # ── Rate Limiting ────────────────────────────────────────
    MAX_RETRIES: int = 5
    RETRY_DELAY: float = 2.0
    TIMEOUT: float = 60.0
    LLM_TIMEOUT_SECONDS: float = Field(
        300,
        description=(
            "Per-call LLM API timeout in seconds. Reasoning / preview models "
            "(Gemini 3.1 Pro, o3, Opus) often need 300–600. Override in .env "
            "or per-model via benchmarks/config/models.yaml timeout_seconds."
        ),
    )

    # ── Workflow ─────────────────────────────────────────────
    MAX_CONCURRENT_WORKFLOWS: int = 5
    WORKFLOW_TIMEOUT: int = 3600
    DEFAULT_WORKFLOW_PARAMS: Dict[str, Any] = {
        "threads": 4,
        "memory": "16G",
    }

    # ── Pipeline Generation ──────────────────────────────────
    PIPELINE_FORMAT: str = Field("shell", description="shell | nextflow | snakemake")
    PIPELINE_PROFILE: str = Field("local", description="Nextflow profile (local, docker, singularity, slurm)")

    # ── Executor ─────────────────────────────────────────────
    EXECUTOR_TYPE: str = "local"
    HPC_SYSTEM: str = "slurm"
    HPC_QUEUE: str = "all.q"
    HPC_DEFAULT_MEMORY: str = "4G"
    HPC_DEFAULT_CPUS: int = 1
    HPC_DEFAULT_TIME: int = 60

    # Aliases used by CGATExecutor
    SLURM_QUEUE: str = "all.q"
    SLURM_DEFAULT_MEMORY: str = "4G"
    SLURM_DEFAULT_CPUS: int = 1

    # ── Kubernetes ───────────────────────────────────────────
    KUBERNETES_ENABLED: bool = False
    KUBERNETES_NAMESPACE: str = "default"
    KUBERNETES_SERVICE_ACCOUNT: str = "default"
    KUBERNETES_IMAGE: str = "python:3.11"
    KUBERNETES_CPU_REQUEST: str = "0.5"
    KUBERNETES_CPU_LIMIT: str = "1.0"
    KUBERNETES_MEMORY_REQUEST: str = "512Mi"
    KUBERNETES_MEMORY_LIMIT: str = "1Gi"
    KUBERNETES_JOB_TTL: int = 3600

    # ── Monitoring ───────────────────────────────────────────
    ENABLE_MONITORING: bool = True
    METRICS_PORT: int = 9090
    LOG_LEVEL: str = "INFO"

    @field_validator("LOG_LEVEL")
    def validate_log_level(cls, v: str) -> str:
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in valid_levels:
            raise ValueError(f"Invalid log level. Must be one of: {valid_levels}")
        return v.upper()

    # ── Properties ───────────────────────────────────────────

    @property
    def active_api_key(self) -> Optional[str]:
        """Get the API key for the currently-configured LLM provider.

        Bedrock and Ollama do not use a conventional API key: Bedrock uses
        the AWS credential chain; Ollama returns a sentinel so callers that
        only check for a non-empty key continue to work.
        """
        key_map = {
            "openai": self.OPENAI_API_KEY,
            "anthropic": self.ANTHROPIC_API_KEY,
            "google": self.GOOGLE_API_KEY,
            "ollama": "ollama",
            "bedrock": "bedrock",
        }
        return key_map.get(self.LLM_PROVIDER.lower())

    def get_workflow_param(self, param_name: str, default: Any = None) -> Any:
        """Get default workflow parameter."""
        return self.DEFAULT_WORKFLOW_PARAMS.get(param_name, default)


# Create global settings instance
settings = Settings()
