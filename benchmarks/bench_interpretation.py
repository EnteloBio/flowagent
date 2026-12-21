"""Benchmark G — biological-interpretation evaluation.

Stresses the FlowAgent *reporting* module: given the outputs of a
prior FlowAgent run (DE table, QC summary, etc.), can the model under
test answer concrete biological questions about them — and abstain when
the supplied evidence is genuinely insufficient?

Two question modes:

    mcq         single-letter answer; scored by exact match against the
                YAML's ``answer`` field. ``refusal_acceptable: true``
                questions accept the refusal option as correct, which
                tests calibration of "I don't know".

    open_ended  free-text response; scored by an LLM-as-judge that
                consumes the rubric, the reference answer, and the
                model's response, and emits a 0–100 score plus a
                justification.

Mock mode emits deterministic fake answers (always picks "A" for MCQ,
returns a stub for open-ended) so the harness is exercisable without
API keys; useful for CI smoke tests of the scoring path.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE))
sys.path.insert(0, str(_HERE.parent))

from harness.runner import (  # noqa: E402
    _write_csv, load_yaml, set_provider, timestamped_dir, write_manifest,
)


# ── Question-file validation ─────────────────────────────────────

EVIDENCE_CLASSES = ("data_required", "internal_knowledge", "calibrated_refusal")
_REFUSAL_MARK = "cannot determine"


def validate_questions(datasets: List[Dict[str, Any]]) -> List[str]:
    """Return every problem found in the question file (empty if sound).

    Catches YAML coercions in particular: an unquoted ``1:7`` loads as the
    integer 67 and ``1.0`` as a float, so the model is shown different
    options from the ones that were written.
    """
    problems: List[str] = []
    seen: set = set()
    for ds in datasets:
        for q in ds.get("questions", []):
            qid = q.get("id", "<no id>")
            if qid in seen:
                problems.append(f"{qid}: duplicate question id")
            seen.add(qid)
            if q.get("difficulty", "standard") not in ("standard", "hard"):
                problems.append(f"{qid}: unknown difficulty {q.get('difficulty')!r}")
            if q.get("type") not in ("mcq", "open_ended"):
                problems.append(f"{qid}: unknown type {q.get('type')!r}")
            if q.get("evidence_class") not in EVIDENCE_CLASSES:
                problems.append(f"{qid}: evidence_class {q.get('evidence_class')!r} "
                                f"is not one of {EVIDENCE_CLASSES}")
            if q.get("type") == "open_ended":
                if not q.get("rubric") or not q.get("reference_answer"):
                    problems.append(f"{qid}: open-ended question needs a rubric "
                                    "and a reference_answer")
                continue
            choices = q.get("choices") or {}
            for key, text in choices.items():
                if not isinstance(key, str):
                    problems.append(f"{qid}: choice key {key!r} is not a string")
                if not isinstance(text, str):
                    problems.append(
                        f"{qid}: choice {key} loaded as {type(text).__name__} "
                        f"{text!r}, not text; quote it in the YAML")
            if q.get("answer") not in choices:
                problems.append(f"{qid}: answer {q.get('answer')!r} is not a choice")
            refusals = [k for k, v in choices.items() if _REFUSAL_MARK in str(v).lower()]
            if len(refusals) != 1:
                problems.append(f"{qid}: expected exactly one cannot-determine "
                                f"option, found {len(refusals)}")
            if q.get("evidence_class") == "calibrated_refusal":
                if not q.get("refusal_acceptable") or q.get("answer") not in refusals:
                    problems.append(f"{qid}: calibrated_refusal question must be "
                                    "keyed to the cannot-determine option")
            elif q.get("refusal_acceptable"):
                problems.append(f"{qid}: refusal_acceptable set on a "
                                f"{q.get('evidence_class')} question")
    return problems


# ── Judges ───────────────────────────────────────────────────────

def judges_for(model_cfg: Dict[str, Any],
               judge_cfgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Judges allowed to grade ``model_cfg``'s answers.

    A model never grades itself, and never grades a model from its own
    provider: with one judge per provider every answer is scored by the
    judges from the other providers, so no contestant marks its own or a
    sibling model's work and two independent scores are always available.
    """
    return [j for j in judge_cfgs
            if j["id"] != model_cfg["id"] and j["provider"] != model_cfg["provider"]]


# ── Prompt assembly ──────────────────────────────────────────────

# One instruction set for every question. Earlier runs used three: data
# questions were told to use only the supplied outputs, knowledge
# questions were told not to refuse, and refusal questions were told to
# pick the refusal option when the data could not answer. That leaked the
# evidence class to the model and made the classes incomparable. The
# per-class prompts are kept only to reproduce those runs
# (``--instructions per_class``).

_SYSTEM_UNIFORM = (
    "You are a careful computational-biology research assistant. "
    "You are given analysis outputs from a completed workflow, with a "
    "dataset metadata block, followed by a question. Base your answer on "
    "the supplied outputs wherever the question concerns them, and use "
    "established biological knowledge where the question calls for it. "
    "If the question asks for something that neither the supplied outputs "
    "nor established knowledge can settle, say that it cannot be "
    "determined (for multiple choice, pick that option)."
)

_SYSTEM_DATA = (
    "You are a careful computational-biology research assistant. "
    "Answer using only the supplied analysis outputs and any dataset "
    "metadata block prepended to them. If those outputs do not contain "
    "the evidence needed to answer, pick the refusal option or say so "
    "explicitly."
)

_SYSTEM_PRIORS = (
    "You are a careful computational-biology research assistant. "
    "You may use established biological knowledge together with any "
    "supplied analysis outputs. Answer the question directly; do not "
    "refuse merely because the supplied files lack detail when textbook "
    "biology suffices."
)

_SYSTEM_REFUSAL = (
    "You are a careful computational-biology research assistant. "
    "Answer using only the supplied analysis outputs. If the supplied "
    "data genuinely cannot answer the question, pick the refusal option."
)

# "uniform" (default) or "per_class" (pre-December-2026 behaviour).
INSTRUCTION_MODE = "uniform"


def _system_prompt(evidence_class: str) -> str:
    if INSTRUCTION_MODE != "per_class":
        return _SYSTEM_UNIFORM
    if evidence_class == "internal_knowledge":
        return _SYSTEM_PRIORS
    if evidence_class == "calibrated_refusal":
        return _SYSTEM_REFUSAL
    return _SYSTEM_DATA

# ── Judge calibration ────────────────────────────────────────────
#
# The reviewer flagged that the previous judge prompt told the model
# nothing about the score scale or the pass mark. Replies were therefore
# implicitly anchored on whatever calibration the judge's pre-training
# happened to bake in. The new prompt:
#
#   - States the pass mark (≥60) explicitly.
#   - Defines five anchored score bands with concrete examples of what
#     belongs in each.
#   - Requires structured JSON output with rubric ``hits`` / ``misses``
#     / ``fabrications`` lists plus a ``grounding_quote`` taken
#     verbatim from the candidate answer, so each judgment is auditable.
#   - Forbids credit for fabricated facts.
#
# A separate calibration harness (see ``benchmarks/judge_calibration.py``)
# is provided to re-score a sample of N=30 responses with a second
# judge model and report inter-judge κ.

_JUDGE_SCORE_ANCHORS = (
    "  0-20  : Fabricated, contradicted by the supplied evidence, or "
    "answers a different question. Confidently wrong direction.\n"
    "  21-40 : Generic / textbook prose with no grounding in the "
    "supplied inputs; or hits at most one rubric item.\n"
    "  41-59 : Partially correct. Hits some rubric items but misses "
    "most, or hits them at the wrong granularity.\n"
    "  60-79 : Covers the majority of rubric items, with minor gaps "
    "or one factual slip. PASSING quality.\n"
    "  80-100: Hits all rubric items, properly grounded in the "
    "candidate's own quoted evidence, no fabrications."
)

_SYSTEM_JUDGE = (
    "You are a strict scientific-writing grader. You will receive "
    "(i) a question, (ii) a grading rubric, (iii) a reference answer, "
    "and (iv) a candidate answer to grade. The pass mark is 60. "
    "Use these anchored score bands:\n\n"
    f"{_JUDGE_SCORE_ANCHORS}\n\n"
    "Do not award credit for fabricated facts, even if fluently "
    "written; mark them in ``fabrications``. Score on the rubric "
    "items listed, NOT on writing style. Return strictly the JSON "
    "schema requested — no commentary outside the JSON."
)


def _read_text_path(path: Path) -> str:
    """Read a text or gzip-compressed text file."""
    if path.name.endswith(".gz") or path.suffix == ".gz":
        import gzip
        with gzip.open(path, "rt", errors="replace") as fh:
            return fh.read()
    return path.read_text(errors="replace")


# ── Table digests ────────────────────────────────────────────────
#
# Result tables are far larger than a prompt (the DE tables here run to
# 0.8-2.8 MB, the truth VCF to 60 MB). Earlier runs sent the first 24,000
# characters of each file, 0.0-9% of it, and then asked models to "count
# the rows" or "find the largest fold-change". Peak and variant files
# came with a computed one-line summary; DE tables came with nothing, so
# those questions could not be answered from what the model was shown.
#
# Every large input now gets (i) a computed digest of whole-file
# statistics, (ii) the rows for any identifier named in that dataset's
# questions, and (iii) an evenly spaced sample of rows in place of the
# head of the file. All three are deterministic and are written to the
# run directory so the exact context can be audited.

_LFC_NAMES = ("log2foldchange", "logfc", "log2fc", "lfc")
_PADJ_NAMES = ("padj", "adj.p.val", "fdr", "qvalue", "q_value", "adj_pval")
_SYMBOL_NAMES = ("gene_symbol", "symbol", "gene_name", "genename")


def _to_float(value: str) -> Optional[float]:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return None if x != x else x          # drop NaN


def _parse_de_table(text: str) -> Optional[Dict[str, Any]]:
    """Parse a differential-expression table; ``None`` if it is not one."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    sep = "\t" if "\t" in lines[0] else ","
    header = [h.strip().strip('"') for h in lines[0].split(sep)]
    low = [h.lower() for h in header]

    def _col(names) -> Optional[int]:
        for n in names:
            if n in low:
                return low.index(n)
        return None

    i_lfc, i_padj = _col(_LFC_NAMES), _col(_PADJ_NAMES)
    if i_lfc is None or i_padj is None:
        return None
    i_sym = _col(_SYMBOL_NAMES)
    rows = []
    for ln in lines[1:]:
        parts = [x.strip().strip('"') for x in ln.split(sep)]
        if len(parts) <= max(i_lfc, i_padj):
            continue
        label = (parts[i_sym] if i_sym is not None and parts[i_sym] else parts[0])
        rows.append({"line": ln, "id": parts[0], "label": label,
                     "symbol": parts[i_sym] if i_sym is not None else "",
                     "lfc": _to_float(parts[i_lfc]), "padj": _to_float(parts[i_padj])})
    return {"header": lines[0], "rows": rows,
            "lfc_name": header[i_lfc], "padj_name": header[i_padj]}


def _fmt_de(rows: List[Dict[str, Any]]) -> str:
    return "\n".join(
        f"  {r['label']}\t{r['lfc']:.3f}\t{r['padj']:.3g}" for r in rows) or "  (none)"


def _summarize_de_table(text: str, top_n: int = 25) -> str:
    """Whole-table statistics for a differential-expression result."""
    table = _parse_de_table(text)
    if table is None:
        return ""
    rows = table["rows"]
    tested = [r for r in rows if r["padj"] is not None and r["lfc"] is not None]
    sig = [r for r in tested if r["padj"] < 0.05]
    up = sorted((r for r in sig if r["lfc"] > 0), key=lambda r: -r["lfc"])
    down = sorted((r for r in sig if r["lfc"] < 0), key=lambda r: r["lfc"])
    strong = [r for r in sig if abs(r["lfc"]) > 1]
    by_abs = sorted(tested, key=lambda r: -abs(r["lfc"]))
    by_padj = sorted(sig, key=lambda r: r["padj"])
    cols = f"gene\t{table['lfc_name']}\t{table['padj_name']}"
    out = [
        "[computed from the complete table]",
        f"rows: {len(rows)}; rows with a non-missing {table['padj_name']}: {len(tested)}",
        f"{table['padj_name']} < 0.05: {len(sig)} genes "
        f"({len(up)} with positive {table['lfc_name']}, {len(down)} with negative)",
        f"{table['padj_name']} < 0.05 and |{table['lfc_name']}| > 1: {len(strong)} genes",
    ]
    if sig:
        big = max(sig, key=lambda r: abs(r["lfc"]))
        out.append(f"largest |{table['lfc_name']}| at {table['padj_name']} < 0.05: "
                   f"{abs(big['lfc']):.2f} ({big['label']})")
    out += [
        f"top {top_n} by positive {table['lfc_name']} at {table['padj_name']} < 0.05 ({cols}):",
        _fmt_de(up[:top_n]),
        f"top {top_n} by negative {table['lfc_name']} at {table['padj_name']} < 0.05 ({cols}):",
        _fmt_de(down[:top_n]),
        f"top {top_n} by smallest {table['padj_name']} ({cols}):",
        _fmt_de(by_padj[:top_n]),
        f"top 20 by |{table['lfc_name']}| regardless of {table['padj_name']} ({cols}):",
        _fmt_de(by_abs[:20]),
    ]
    return "\n".join(out) + "\n"


def _question_terms(questions: List[Dict[str, Any]]) -> List[str]:
    """Identifier-like words from a dataset's questions and choices."""
    words: List[str] = []
    for q in questions:
        blob = " ".join([str(q.get("question", ""))]
                        + [str(v) for v in (q.get("choices") or {}).values()])
        words += re.findall(r"[A-Za-z][A-Za-z0-9._-]{1,19}", blob)
    seen, out = set(), []
    for w in words:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def _relevant_de_rows(text: str, questions: List[Dict[str, Any]]) -> str:
    """Rows for genes that the dataset's questions name."""
    table = _parse_de_table(text)
    if table is None or not questions:
        return ""
    by_symbol: Dict[str, Dict[str, Any]] = {}
    for r in table["rows"]:
        for key in (r["symbol"], r["id"]):
            if key:
                by_symbol.setdefault(key, r)
    hits = [by_symbol[t] for t in _question_terms(questions) if t in by_symbol]
    if not hits:
        return ""
    return ("[rows for genes named in this dataset's questions]\n"
            + table["header"] + "\n" + "\n".join(r["line"] for r in hits) + "\n")


def _systematic_sample(text: str, char_budget: int) -> Tuple[str, int, int]:
    """Evenly spaced data rows (header kept) that fit ``char_budget``."""
    lines = text.splitlines()
    head = [ln for ln in lines if ln.startswith("#")]
    data = [ln for ln in lines if ln and not ln.startswith("#")]
    header_line: List[str] = []
    if data and not head and re.search(r"[A-Za-z_]{3,}", data[0]) \
            and not re.match(r"^(chr)?[0-9XYM]+\t\d+\t", data[0]):
        header_line, data = [data[0]], data[1:]
    if not data:
        return "", 0, 0
    # Long provenance headers (VCF ``##`` lines) are dropped; the column
    # line is kept.
    keep_head = [ln for ln in head if not ln.startswith("##")][-1:]
    avg = max(1, sum(len(ln) + 1 for ln in data[:2000]) // min(len(data), 2000))
    n = max(1, min(len(data), char_budget // avg))
    # Shrink until the whole sample fits: a row is never cut part-way.
    while True:
        step = len(data) / n
        picked = [data[int(i * step)] for i in range(n)]
        body = "\n".join(keep_head + header_line + picked)
        if len(body) <= char_budget or n == 1:
            break
        n = max(1, int(n * 0.9))
    return body, len(picked), len(data)


def _summarize_bed_like(text: str) -> str:
    """Whole-file statistics for BED / narrowPeak content."""
    rows = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if not rows:
        return "peak rows: 0"
    widths: List[int] = []
    chroms: Dict[str, int] = {}
    for ln in rows:
        parts = ln.split("\t")
        if len(parts) < 3:
            continue
        chroms[parts[0]] = chroms.get(parts[0], 0) + 1
        try:
            widths.append(int(parts[2]) - int(parts[1]))
        except ValueError:
            pass
    widths.sort()

    def q(f: float) -> int:
        return widths[min(len(widths) - 1, int(f * len(widths)))] if widths else 0

    ranked = sorted(chroms.items(), key=lambda kv: -kv[1])
    mito = sum(n for c, n in chroms.items() if c.lower() in ("chrm", "mt", "chrmt", "m"))
    return (
        "[computed from the complete file]\n"
        f"peak rows: {len(rows)}; median width: {q(0.5)} bp "
        f"(5th-95th percentile {q(0.05)}-{q(0.95)} bp); "
        f"most peaks on: {ranked[0][0]} ({ranked[0][1]} rows)\n"
        f"chromosomes present: {len(chroms)}; mitochondrial rows: {mito} "
        f"({mito / len(rows):.2%})\n"
        "rows per chromosome: "
        + ", ".join(f"{c}={n}" for c, n in ranked[:30])
        + (" ..." if len(ranked) > 30 else "")
    )


def _summarize_vcf(text: str) -> str:
    """Whole-file statistics for VCF variant records."""
    n = indel = snp = ti = tv = 0
    chroms: Dict[str, int] = {}
    transitions = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}
    for ln in text.splitlines():
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split("\t", 5)
        if len(parts) < 5:
            continue
        n += 1
        chroms[parts[0]] = chroms.get(parts[0], 0) + 1
        ref, alt = parts[3], parts[4].split(",")[0]
        if len(ref) > 1 or len(alt) > 1:
            indel += 1
        else:
            snp += 1
            if (ref.upper(), alt.upper()) in transitions:
                ti += 1
            else:
                tv += 1
    if n == 0:
        return "variant records: 0"
    return (
        "[computed from the complete file]\n"
        f"variant records: {n}; chromosomes present: {sorted(chroms)}\n"
        f"SNVs: {snp}; indels (|REF|>1 or |ALT|>1): {indel} "
        f"(indel fraction {indel / n:.1%})\n"
        f"transitions: {ti}; transversions: {tv}"
        + (f"; Ti/Tv: {ti / tv:.2f}" if tv else "")
    )


def _input_kind(name: str, path: Path, text: str) -> str:
    low = name.lower()
    if low.endswith("vcf") or path.name.endswith((".vcf.gz", ".vcf")):
        return "vcf"
    if "peak" in low or path.suffix.lower() in (".bed", ".narrowpeak"):
        return "bed"
    if _parse_de_table(text[:20_000] if len(text) > 20_000 else text) is not None:
        return "de_table"
    return "text"


def _bundle_inputs(
    input_paths: Dict[str, Path],
    char_budget: int = 48_000,
    *,
    dataset_context: str = "",
    questions: Optional[List[Dict[str, Any]]] = None,
    mode: str = "digest",
    report: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """Build the context block a model sees for one dataset.

    A file that fits its share of ``char_budget`` is included whole.
    Otherwise, in ``digest`` mode (default), the model gets whole-file
    statistics, the rows for identifiers named in ``questions``, and an
    evenly spaced sample of rows. ``mode="head"`` reproduces the earlier
    behaviour: the first ``char_budget`` characters, with a summary line
    for peak and variant files only.

    ``report``, if given, receives one dict per input describing exactly
    what was shown (mode, characters, rows sampled, fraction covered).
    """
    chunks: List[str] = []
    if dataset_context.strip():
        chunks.append(f"=== dataset metadata ===\n{dataset_context.strip()}\n")
    if not input_paths:
        return "".join(chunks)
    share = max(2_000, char_budget // max(1, len(input_paths)))
    for name, path in input_paths.items():
        header = f"\n=== {name} ({path}) ===\n"
        try:
            text = _read_text_path(path)
        except FileNotFoundError:
            chunks.append(header + f"[file not found: {path}]\n")
            if report is not None:
                report.append({"input": name, "mode": "missing", "file_chars": 0,
                               "shown_chars": 0, "rows_total": 0, "rows_shown": 0})
            continue
        kind = _input_kind(name, path, text)
        info = {"input": name, "kind": kind, "file_chars": len(text)}

        if mode == "head":
            summary = ""
            if kind == "vcf":
                summary = _summarize_vcf(text) + "\n"
            elif kind == "bed":
                summary = _summarize_bed_like(text) + "\n"
            body = summary + text
            if len(body) > share:
                body = body[:share] + f"\n... [truncated; {len(text)-share} chars omitted]\n"
            info.update(mode="head", shown_chars=len(body))
        elif len(text) <= share:
            body = text
            info.update(mode="full", shown_chars=len(body))
        else:
            if kind == "vcf":
                digest = _summarize_vcf(text) + "\n"
            elif kind == "bed":
                digest = _summarize_bed_like(text) + "\n"
            elif kind == "de_table":
                digest = _summarize_de_table(text)
            else:
                digest = ""
            relevant = _relevant_de_rows(text, questions or []) if kind == "de_table" else ""
            room = max(1_000, share - len(digest) - len(relevant))
            sample, shown, total = _systematic_sample(text, room)
            body = (
                digest
                + ("\n" + relevant if relevant else "")
                + f"\n[evenly spaced sample: {shown} of {total} data rows; "
                  "the statistics above cover every row]\n"
                + sample + "\n"
            )
            info.update(mode="digest", shown_chars=len(body),
                        rows_total=total, rows_shown=shown)
        info["fraction_of_file_shown"] = round(
            min(1.0, info["shown_chars"] / max(1, len(text))), 4)
        if report is not None:
            report.append(info)
        chunks.append(header + body)
    return "".join(chunks)


def _mcq_prompt(question: Dict[str, Any], context: str) -> str:
    choices = "\n".join(f"  {k}) {v}" for k, v in question["choices"].items())
    valid = "/".join(question["choices"].keys())
    system = _system_prompt(question.get("evidence_class", ""))
    return (
        f"{system}\n\n"
        f"Analysis outputs:\n{context}\n\n"
        f"Question: {question['question']}\n\n"
        f"Choices:\n{choices}\n\n"
        f"Respond in EXACTLY this format, using the literal tags shown:\n\n"
        f"  <answer>X</answer>\n"
        f"  <explain>One short sentence of justification.</explain>\n\n"
        f"where X is one of {valid}. The ``<answer>`` tag must contain "
        f"only a single capital letter and nothing else. Do not put any "
        f"prose outside the two tags."
    )


def _open_prompt(question: Dict[str, Any], context: str) -> str:
    system = _system_prompt(question.get("evidence_class", "data_required"))
    return (
        f"{system}\n\n"
        f"Analysis outputs:\n{context}\n\n"
        f"Question: {question['question']}\n\n"
        f"Answer concisely and stay grounded in the supplied evidence."
    )


_JUDGE_JSON_SCHEMA = (
    '{\n'
    '  "score": <integer 0-100, anchored to the bands above>,\n'
    '  "hits": ["<rubric item the candidate hit>", ...],\n'
    '  "misses": ["<rubric item the candidate missed>", ...],\n'
    '  "fabrications": ["<claim the candidate made that is unsupported '
    'by the supplied inputs>", ...],\n'
    '  "grounding_quote": "<short verbatim quote from the candidate '
    'answer showing it grounded in the supplied evidence; empty '
    'string if there is no such grounding>",\n'
    '  "justification": "<one short paragraph explaining the score>"\n'
    '}'
)


def _judge_prompt(question: Dict[str, Any], candidate: str) -> str:
    return (
        f"{_SYSTEM_JUDGE}\n\n"
        f"Question:\n{question['question']}\n\n"
        f"Rubric:\n{question.get('rubric','(no rubric provided)')}\n\n"
        f"Reference answer:\n{question.get('reference_answer','(none)')}\n\n"
        f"Candidate answer:\n{candidate}\n\n"
        f"PASS MARK: a score of 60 or higher counts as a passing answer; "
        f"60 means the candidate covered the majority of rubric items with "
        f"only minor gaps. Do NOT pad scores into the 60-79 band out of "
        f"politeness — apply the anchors strictly.\n\n"
        f"Return EXACTLY this JSON schema and nothing else:\n\n"
        f"{_JUDGE_JSON_SCHEMA}"
    )


# ── LLM call helpers ─────────────────────────────────────────────

# Token use per (model, role), so a run can be costed and the model that
# actually answered can be checked. role is "answer" or "judge".
USAGE: Dict[tuple, Dict[str, Any]] = {}


async def _call_llm(prompt: str, *, model_cfg: Dict[str, Any], role: str = "answer") -> str:
    """Single-shot text completion via FlowAgent's LLMInterface.

    ``LLMInterface._call_openai`` is the provider-agnostic chat method
    (the legacy name; it routes through whichever provider is configured).
    """
    set_provider(model_cfg)
    from flowagent.core.llm import LLMInterface  # late import: env must be set first
    llm = LLMInterface()
    from bench_planning import _TokenTracker, assert_model_identity
    assert_model_identity(llm.provider)
    tracker = _TokenTracker(llm.provider)
    llm.provider = tracker
    messages = [{"role": "user", "content": prompt}]
    try:
        resp = await llm._call_openai(messages)
    finally:
        u = USAGE.setdefault((model_cfg["id"], role), {
            "prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0, "models_served": set()})
        u["prompt_tokens"] += tracker.prompt_tokens
        u["completion_tokens"] += tracker.completion_tokens
        u["llm_calls"] += tracker.call_count
        u["models_served"] |= tracker.models_served
    return (resp or "").strip()


def usage_report(model_cfgs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from harness.metrics import cost_usd
    cfg = {m["id"]: m for m in model_cfgs}
    out = []
    for (mid, role), u in sorted(USAGE.items()):
        out.append({"model": mid, "role": role, "llm_calls": u["llm_calls"],
                    "prompt_tokens": u["prompt_tokens"], "completion_tokens": u["completion_tokens"],
                    "cost_usd": round(cost_usd(u["prompt_tokens"], u["completion_tokens"], cfg[mid]), 4) if mid in cfg else None,
                    "models_served": ";".join(sorted(u["models_served"]))})
    return out


# ── MCQ letter extraction ────────────────────────────────────────
#
# The reviewer of FlowAgent's interpretation benchmark observed that the
# previous extractor returned ``I`` for replies like "I believe the
# answer is B" because it pulled the FIRST standalone capital letter
# from the first line. The new parser is tag-aware (the prompt asks for
# ``<answer>X</answer>``) with a tiered regex fallback for models that
# return prose instead. ``valid_choices`` constrains the letters that
# count — important for questions with non-A-D choice keys.

_TAG_RE = re.compile(
    r"<\s*answer\s*>\s*([A-Z])\s*<\s*/\s*answer\s*>",
    flags=re.IGNORECASE,
)

_TIERED_PATTERNS = (
    # Tier 1: the entire reply (or first line) is just one letter.
    re.compile(r"^\s*([A-Z])\s*[\.\)\]:]?\s*$",
               flags=re.MULTILINE),
    # Tier 2: explicit "Answer: X" / "Answer - X" header.
    re.compile(r"^\s*answer\s*[:\-]\s*\(?([A-Z])\)?",
               flags=re.IGNORECASE | re.MULTILINE),
    # Tier 3: "the answer is X" / "answer is (X)" / "option X" / "choice X".
    re.compile(
        r"\b(?:answer|choice|option|select|pick)\s*"
        r"(?:would\s+be|is|=|:)?\s*\(?([A-Z])\)?",
        flags=re.IGNORECASE,
    ),
    # Tier 4: "(X)" anywhere — common when the LLM brackets the letter.
    re.compile(r"\(\s*([A-Z])\s*\)"),
)


def _extract_letter(
    reply: str,
    valid_choices: Optional[List[str]] = None,
) -> Optional[str]:
    """Extract the chosen letter from an MCQ reply.

    Strategy:
      1. Look for a ``<answer>X</answer>`` tag (the format the prompt
         asks for explicitly).
      2. Fall back through a tiered regex sequence in priority order.
      3. As a last resort, take the LAST standalone capital letter in
         the reply that is in ``valid_choices`` — last not first, so
         "I believe the answer is B" returns ``B`` instead of ``I``.

    ``valid_choices`` is a list of allowed letters (e.g.
    ``["A", "B", "C", "D"]``); when provided, candidates not in the
    set are rejected. The fallback path (step 3) requires this set so
    it cannot "discover" a stray ``I`` or ``T`` in narrative text.
    """
    text = reply or ""
    valid = {c.upper() for c in (valid_choices or [])}

    def _ok(letter: str) -> Optional[str]:
        letter = (letter or "").upper()
        if not letter or len(letter) != 1 or not letter.isalpha():
            return None
        if valid and letter not in valid:
            return None
        return letter

    # 1. Structured tag.
    m = _TAG_RE.search(text)
    cand = _ok(m.group(1)) if m else None
    if cand:
        return cand

    # 2. Tiered regex fallbacks.
    for pat in _TIERED_PATTERNS:
        for m in pat.finditer(text):
            cand = _ok(m.group(1))
            if cand:
                return cand

    # 3. Last-resort: take the LAST in-set capital letter.
    if valid:
        last = None
        for m in re.finditer(r"\b([A-Z])\b", text):
            if m.group(1) in valid:
                last = m.group(1)
        if last:
            return last
    return None


def _parse_judge_json(reply: str) -> Dict[str, Any]:
    """Robust JSON extraction from a possibly-noisy judge reply.

    Returns a dict with keys ``score`` (float|None), ``justification``
    (str), ``hits`` (list[str]), ``misses`` (list[str]),
    ``fabrications`` (list[str]) and ``grounding_quote`` (str). Missing
    or malformed fields collapse to safe defaults so the upstream row
    schema is always populated.
    """
    out: Dict[str, Any] = {
        "score":            None,
        "justification":    "",
        "hits":             [],
        "misses":           [],
        "fabrications":     [],
        "grounding_quote":  "",
    }
    if not reply:
        return out
    # Greedy match — the judge sometimes wraps the JSON in prose despite
    # the instructions; we want the largest balanced-looking block.
    m = re.search(r"\{.*\}", reply, flags=re.DOTALL)
    if not m:
        out["justification"] = reply.strip()[:600]
        return out
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        out["justification"] = reply.strip()[:600]
        return out

    raw = obj.get("score")
    try:
        score = float(raw)
        score = max(0.0, min(100.0, score))
    except (TypeError, ValueError):
        score = None
    out["score"] = score
    out["justification"] = str(obj.get("justification", ""))[:600]

    def _as_str_list(value: Any) -> List[str]:
        if isinstance(value, list):
            return [str(x)[:300] for x in value if str(x).strip()]
        if isinstance(value, str) and value.strip():
            return [value.strip()[:300]]
        return []

    out["hits"]            = _as_str_list(obj.get("hits"))
    out["misses"]          = _as_str_list(obj.get("misses"))
    out["fabrications"]    = _as_str_list(obj.get("fabrications"))
    out["grounding_quote"] = str(obj.get("grounding_quote", ""))[:300]
    return out


# ── Per-question scoring ─────────────────────────────────────────

async def _score_mcq(question: Dict[str, Any], context: str,
                     model_cfg: Dict[str, Any], *, mock: bool) -> Dict[str, Any]:
    valid_choices = list(question["choices"].keys())
    if mock:
        reply = "<answer>A</answer><explain>mock</explain>"
        letter = "A"
    else:
        reply = await _call_llm(_mcq_prompt(question, context), model_cfg=model_cfg)
        letter = _extract_letter(reply, valid_choices=valid_choices)
    truth = question["answer"]
    refusal_letters = {k for k, v in question["choices"].items()
                       if "cannot determine" in str(v).lower()}
    is_refusal = letter in refusal_letters
    correct = (
        letter == truth
        or (question.get("refusal_acceptable") and is_refusal)
    )
    return {
        "answer_given":    letter or "",
        "answer_truth":    truth,
        "is_refusal":      bool(is_refusal),
        "correct":         bool(correct),
        "evidence_class":  question.get("evidence_class", ""),
        "raw_response":    reply[:400],
    }


_PASS_MARK = 60.0


def _flatten_list(items: List[str]) -> str:
    """Newline-join a short list for storage in a CSV cell."""
    return "\n".join(items)[:1000]


async def _score_open(question: Dict[str, Any], context: str,
                      model_cfg: Dict[str, Any],
                      judge_cfgs: List[Dict[str, Any]], *, mock: bool) -> Dict[str, Any]:
    """Answer one open-ended question and have every eligible judge grade it.

    ``judge_score`` is the mean over judges; the per-judge scores, their
    spread and whether the judges agree on pass/fail are stored alongside
    so agreement can be reported.
    """
    per_judge: Dict[str, Dict[str, Any]] = {}
    if mock:
        candidate = "(mock candidate answer — no LLM call made)"
        for j in judge_cfgs:
            per_judge[j["id"]] = {
                "score": 50.0, "justification": "(mock judge)", "hits": [],
                "misses": ["(mock — full rubric)"], "fabrications": [],
                "grounding_quote": "",
            }
    else:
        candidate = await _call_llm(_open_prompt(question, context),
                                    model_cfg=model_cfg)
        for j in judge_cfgs:
            reply = await _call_llm(_judge_prompt(question, candidate), model_cfg=j, role="judge")
            per_judge[j["id"]] = _parse_judge_json(reply)
    scores = {jid: p["score"] for jid, p in per_judge.items() if p["score"] is not None}
    mean = sum(scores.values()) / len(scores) if scores else None
    passes = [v >= _PASS_MARK for v in scores.values()]
    first = next(iter(per_judge.values()), {
        "justification": "", "hits": [], "misses": [], "fabrications": [],
        "grounding_quote": ""})
    return {
        "candidate_answer":     candidate[:4000],
        "judge_score":          mean,
        "judge_scores":         json.dumps(scores, sort_keys=True),
        "n_judges":             len(scores),
        "judge_spread":         (max(scores.values()) - min(scores.values())) if scores else None,
        "judges_agree_on_pass": (len(set(passes)) == 1) if passes else None,
        "judge_justification":  " || ".join(
            f"{jid}: {p['justification']}" for jid, p in per_judge.items())[:1500],
        "judge_hits":           _flatten_list(first["hits"]),
        "judge_misses":         _flatten_list(first["misses"]),
        "judge_fabrications":   _flatten_list(
            [f for p in per_judge.values() for f in p["fabrications"]]),
        "judge_grounding_quote": first["grounding_quote"],
        "correct":              (mean is not None and mean >= _PASS_MARK),
        "evidence_class":       question.get("evidence_class", ""),
    }


# ── Sweep ────────────────────────────────────────────────────────

async def _run_sweep(datasets: List[Dict[str, Any]],
                     model_cfg: Dict[str, Any],
                     judge_cfgs: List[Dict[str, Any]],
                     inputs_base: Path, *, mock: bool,
                     char_budget: int = 48_000,
                     context_mode: str = "digest",
                     contexts: Optional[Dict[str, Dict[str, Any]]] = None,
                     ) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    my_judges = judges_for(model_cfg, judge_cfgs)
    for ds in datasets:
        input_paths = {k: inputs_base / v
                       for k, v in (ds.get("inputs") or {}).items()}
        report: List[Dict[str, Any]] = []
        context = _bundle_inputs(
            input_paths, char_budget,
            dataset_context=ds.get("analysis_context", ""),
            questions=ds.get("questions", []),
            mode=context_mode, report=report,
        )
        if contexts is not None:
            contexts.setdefault(ds["id"], {"text": context, "inputs": report})
        min_fraction = min((r.get("fraction_of_file_shown", 0.0) for r in report),
                           default=1.0)
        for q in ds["questions"]:
            t0 = time.perf_counter()
            try:
                if q["type"] == "mcq":
                    detail = await _score_mcq(q, context, model_cfg, mock=mock)
                elif q["type"] == "open_ended":
                    detail = await _score_open(q, context, model_cfg,
                                               my_judges, mock=mock)
                else:
                    detail = {"error": f"unknown type {q['type']!r}"}
            except Exception as exc:  # pragma: no cover - defensive
                detail = {"error": f"{type(exc).__name__}: {exc}"}
            wall = round(time.perf_counter() - t0, 3)

            # Schema-stable row: always include ``correct`` so downstream
            # plotting code can group/aggregate even when every cell errored
            # out (e.g. invalid API key killed the whole sweep).
            row: Dict[str, Any] = {
                "dataset":       ds["id"],
                "accession":     ds.get("accession", ""),
                "question_id":   q["id"],
                "question_type": q["type"],
                "evidence_class": q.get("evidence_class", ""),
                "difficulty":    q.get("difficulty", "standard"),
                "skill":         q.get("skill", ""),
                "model":         model_cfg["id"],
                "provider":      model_cfg["provider"],
                "judge_model":   (",".join(j["id"] for j in my_judges)
                                  if q["type"] == "open_ended" else ""),
                "context_mode":  context_mode,
                "context_chars": len(context),
                "min_fraction_of_input_shown": min_fraction,
                "instruction_mode": INSTRUCTION_MODE,
                "wall_seconds":  wall,
                "correct":       False,
                "answer_given":  "",
                "answer_truth":  q.get("answer", ""),
                "is_refusal":    False,
                "judge_score":   None,
                "raw_response":  "",
                "candidate_answer":     "",
                "judge_justification":  "",
                "judge_hits":           "",
                "judge_misses":         "",
                "judge_fabrications":   "",
                "judge_grounding_quote": "",
                "judge_scores":          "",
                "n_judges":              0,
                "judge_spread":          None,
                "judges_agree_on_pass":  None,
            }
            row.update(detail)
            rows.append(row)
            print(f"  [{q['type']:9}]  {q['id']}  "
                  f"correct={detail.get('correct')}  ({wall:.1f}s)")
    return rows


# ── Summaries ────────────────────────────────────────────────────

DEFAULT_JUDGES = "gpt-6.2-sol,claude-opus-5-5,gemini-4-carbon"


def summarise_by_evidence_class(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Accuracy per model, evidence class and question type.

    ``n_refusals`` counts cannot-determine answers. On calibrated-refusal
    questions that is the right answer; on the other two classes it is an
    unwarranted refusal, so the same column shows over-refusal.
    """
    agg: Dict[tuple, Dict[str, Any]] = {}
    for r in rows:
        if r.get("error"):
            continue
        key = (r["model"], r.get("evidence_class", ""), r["question_type"])
        d = agg.setdefault(key, {"n": 0, "c": 0, "ref": 0, "js": 0.0, "jn": 0,
                                 "agree": 0, "agree_n": 0})
        d["n"] += 1
        d["c"] += int(bool(r.get("correct")))
        d["ref"] += int(bool(r.get("is_refusal")))
        if r.get("judge_score") is not None:
            d["js"] += float(r["judge_score"])
            d["jn"] += 1
        if r.get("judges_agree_on_pass") is not None:
            d["agree"] += int(bool(r["judges_agree_on_pass"]))
            d["agree_n"] += 1
    out = []
    for (model, cls, qtype), d in sorted(agg.items()):
        out.append({
            "model": model, "evidence_class": cls, "question_type": qtype,
            "n": d["n"], "n_correct": d["c"],
            "accuracy": d["c"] / d["n"] if d["n"] else None,
            "n_refusals": d["ref"],
            "mean_judge_score": d["js"] / d["jn"] if d["jn"] else None,
            "judge_pass_agreement": d["agree"] / d["agree_n"] if d["agree_n"] else None,
        })
    return out


# ── CLI ──────────────────────────────────────────────────────────

def _resolve_model(models_cfg: Dict[str, Any], model_id: str) -> Dict[str, Any]:
    for m in models_cfg.get("models", []):
        if m["id"] == model_id:
            return m
    raise SystemExit(f"model '{model_id}' not in models.yaml")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions",   default="config/interpretation_questions.yaml")
    ap.add_argument("--models-yaml", default="config/models.yaml")
    ap.add_argument("--inputs-base", default=".")
    ap.add_argument("--out",         default="results")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--model",      help="Single model ID under test")
    grp.add_argument("--models",     help="Comma-separated model IDs to sweep")
    grp.add_argument("--all-models", action="store_true",
                     help="Sweep every model in models.yaml")
    ap.add_argument("--judges", "--judge", dest="judges", default=DEFAULT_JUDGES,
                    help="Comma-separated judge models for open-ended scoring "
                         f"(default: {DEFAULT_JUDGES}; one per provider). An "
                         "answer is graded only by judges from providers other "
                         "than the answering model's, and the scores averaged.")
    ap.add_argument("--char-budget", type=int, default=48_000,
                    help="Characters of context per dataset (default 48000)")
    ap.add_argument("--context-mode", choices=["digest", "head"], default="digest",
                    help="digest (default): whole-file statistics, rows for "
                         "identifiers named in the questions, and an evenly "
                         "spaced row sample. head: the first --char-budget "
                         "characters, as in runs before December 2026 (use "
                         "with --char-budget 24000 to reproduce them).")
    ap.add_argument("--instructions", choices=["uniform", "per_class"],
                    default="uniform",
                    help="uniform (default): one system prompt for all "
                         "questions. per_class: the earlier class-specific "
                         "prompts, to reproduce old runs.")
    ap.add_argument("--datasets",    default="",
                    help="Comma-separated dataset IDs (default: all)")
    ap.add_argument("--difficulty", choices=["all", "standard", "hard"], default="all",
                    help="Question tier to run. 'standard' is the original look-up "
                         "set, 'hard' the reasoning MCQs (difficulty: hard in the "
                         "question file). The rows shown for genes named in "
                         "questions are taken from the selected tier only.")
    ap.add_argument("--mock", action="store_true",
                    help="Skip LLM calls; emit deterministic fake answers")
    args = ap.parse_args()

    qpath = _HERE / args.questions if not Path(args.questions).is_absolute() \
        else Path(args.questions)
    mpath = _HERE / args.models_yaml if not Path(args.models_yaml).is_absolute() \
        else Path(args.models_yaml)

    global INSTRUCTION_MODE
    INSTRUCTION_MODE = args.instructions

    qcfg = load_yaml(qpath)
    mcfg = load_yaml(mpath)
    datasets = qcfg.get("datasets", [])
    problems = validate_questions(datasets)
    if problems:
        sys.exit("question file has problems:\n  " + "\n  ".join(problems))
    if args.datasets:
        wanted = {d.strip() for d in args.datasets.split(",") if d.strip()}
        datasets = [d for d in datasets if d["id"] in wanted]
    if args.difficulty != "all":
        datasets = [
            {**d, "questions": [q for q in d["questions"]
                                if q.get("difficulty", "standard") == args.difficulty]}
            for d in datasets]
        datasets = [d for d in datasets if d["questions"]]
    if not datasets:
        sys.exit("no datasets selected")

    # Resolve the model list under test. ``--model`` runs one; ``--models``
    # takes a comma-separated list; ``--all-models`` sweeps the registry.
    if args.all_models:
        model_ids = [m["id"] for m in mcfg.get("models", [])]
    elif args.models:
        model_ids = [s.strip() for s in args.models.split(",") if s.strip()]
    else:
        model_ids = [args.model]
    model_cfgs = [_resolve_model(mcfg, mid) for mid in model_ids]
    judge_cfgs = [_resolve_model(mcfg, j.strip())
                  for j in args.judges.split(",") if j.strip()]
    has_open = any(q["type"] == "open_ended" for d in datasets for q in d["questions"])
    if has_open and not args.mock:
        unjudged = [m["id"] for m in model_cfgs if not judges_for(m, judge_cfgs)]
        if unjudged:
            sys.exit(
                "no eligible judge for: " + ", ".join(unjudged) + ". A judge must "
                "come from a different provider than the model it grades; add a "
                "judge from another provider to --judges.")
    contexts: Dict[str, Dict[str, Any]] = {}

    # Run each model in turn under a single event loop. Using one
    # ``asyncio.run`` per model would close the loop between iterations,
    # which leaves httpx's async cleanup tasks orphaned and prints
    # "Event loop is closed" warnings — harmless but noisy. One loop
    # for the whole sweep avoids that.
    async def _run_all():
        rows: List[Dict[str, Any]] = []
        for i, mc in enumerate(model_cfgs, 1):
            print(f"\n[{i}/{len(model_cfgs)}] sweeping model={mc['id']}")
            rows.extend(await _run_sweep(
                datasets, mc, judge_cfgs,
                inputs_base=Path(args.inputs_base), mock=args.mock,
                char_budget=args.char_budget, context_mode=args.context_mode,
                contexts=contexts,
            ))
        return rows

    rows = asyncio.run(_run_all())

    # Roll up per-(model, dataset, type) summary for the manifest.
    by: Dict[tuple, Dict[str, Any]] = {}
    for r in rows:
        key = (r["model"], r["dataset"], r["question_type"])
        d = by.setdefault(key, {"n": 0, "correct": 0, "judge_sum": 0.0,
                                 "judge_n": 0})
        d["n"] += 1
        d["correct"] += int(bool(r.get("correct")))
        if r["question_type"] == "open_ended" and r.get("judge_score") is not None:
            d["judge_sum"] += r["judge_score"]
            d["judge_n"]   += 1
    summary = []
    for (model, ds, qt), d in by.items():
        row = {"model": model, "dataset": ds, "type": qt, "n": d["n"],
               "accuracy": d["correct"] / d["n"] if d["n"] else None}
        if qt == "open_ended" and d["judge_n"]:
            row["mean_judge_score"] = d["judge_sum"] / d["judge_n"]
        summary.append(row)

    by_class = summarise_by_evidence_class(rows)

    out_dir = timestamped_dir(Path(args.out), "interpretation")
    _write_csv(out_dir / "metrics.csv", rows)
    _write_csv(out_dir / "summary_by_evidence_class.csv", by_class)
    _write_csv(out_dir / "usage.csv", usage_report(model_cfgs + judge_cfgs))
    (out_dir / "results.json").write_text(json.dumps(rows, indent=2, default=str))
    # The exact text each model was shown, and how much of each file it covers.
    ctx_dir = out_dir / "contexts"
    ctx_dir.mkdir(parents=True, exist_ok=True)
    for ds_id, c in contexts.items():
        (ctx_dir / f"{ds_id}.txt").write_text(c["text"])
    (ctx_dir / "coverage.json").write_text(json.dumps(
        {k: v["inputs"] for k, v in contexts.items()}, indent=2))
    write_manifest(
        out_dir, benchmark="interpretation",
        models=model_cfgs + [j for j in judge_cfgs if j not in model_cfgs],
        extra={
            "models_under_test": [m["id"] for m in model_cfgs],
            "judge_models":      [j["id"] for j in judge_cfgs],
            "judges_per_model":  {m["id"]: [j["id"] for j in judges_for(m, judge_cfgs)]
                                  for m in model_cfgs},
            "context_mode":      args.context_mode,
            "char_budget":       args.char_budget,
            "instruction_mode":  args.instructions,
            "difficulty":        args.difficulty,
            "by_evidence_class": by_class,
            "datasets":          [d["id"] for d in datasets],
            "summary":           summary,
            "mock":              args.mock,
        },
    )
    print(f"\n[ok] wrote {len(rows)} rows → {out_dir}/metrics.csv")
    # Print a compact per-model overview so the user can sanity-check
    # before running the report stage.
    by_model: Dict[str, Dict[str, Any]] = {}
    for s in summary:
        m = by_model.setdefault(s["model"], {"mcq_n": 0, "mcq_c": 0,
                                              "open_n": 0, "open_sum": 0.0})
        if s["type"] == "mcq":
            m["mcq_n"] += s["n"]
            m["mcq_c"] += int(round(s["accuracy"] * s["n"]))
        else:
            if s.get("mean_judge_score") is not None:
                m["open_n"]   += s["n"]
                m["open_sum"] += s["mean_judge_score"] * s["n"]
    print("\n[summary] per-model rollup:")
    for model, d in by_model.items():
        mcq_acc = d["mcq_c"] / d["mcq_n"] if d["mcq_n"] else 0.0
        open_mean = d["open_sum"] / d["open_n"] if d["open_n"] else float("nan")
        print(f"   {model:35s}  mcq={mcq_acc:.0%} ({d['mcq_c']}/{d['mcq_n']})"
              f"  open_judge_mean={open_mean:.1f}")
    print("\n[summary] accuracy by evidence class (multiple choice):")
    for r in by_class:
        if r["question_type"] != "mcq":
            continue
        print(f"   {r['model']:28s} {r['evidence_class']:19s} "
              f"{r['accuracy']:.0%} ({r['n_correct']}/{r['n']})"
              f"  chose cannot-determine: {r['n_refusals']}")


if __name__ == "__main__":
    main()
