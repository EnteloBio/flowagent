"""Per-prompt input files for the planning benchmarks.

Every planning lane (FlowAgent, the comparator agents and the raw-model
baseline) receives the same list of input-file names for a given prompt,
read from ``corpus/prompt_inputs.yaml``. See that file for why a single
hard-coded RNA-seq pair was not good enough.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

_PATH = Path(__file__).resolve().parent.parent / "corpus" / "prompt_inputs.yaml"
_FIELDS = ("input_files", "paired_end", "organism", "genome_build")


@lru_cache(maxsize=None)
def _load(path: str) -> Dict[str, Dict[str, Any]]:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return data.get("inputs") or {}


def context_for(entry: Dict[str, Any], *, path: Optional[Path] = None) -> Dict[str, Any]:
    """Return the planning context for one prompt entry.

    An ``inputs`` block on the entry itself wins (handy for ad-hoc prompt
    files); otherwise the entry's id is looked up in ``prompt_inputs.yaml``.
    A prompt with no entry gets no input files rather than someone else's.
    """
    spec = entry.get("inputs")
    if spec is None:
        spec = _load(str(path or _PATH)).get(entry.get("id", ""), {})
    files: List[str] = [str(f) for f in (spec.get("input_files") or [])]
    return {
        "input_files": files,
        "paired_end": bool(spec.get("paired_end", True)),
        "organism": str(spec.get("organism", "human")),
        "genome_build": str(spec.get("genome_build", "GRCh38")),
    }


def describe_inputs(context: Optional[Dict[str, Any]]) -> str:
    """One line listing the input files, for prompts sent to bare models."""
    files = (context or {}).get("input_files") or []
    if not files:
        return "Input files: none are present locally."
    return "Input files (already on disk): " + ", ".join(files)
