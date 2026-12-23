"""Generate a bespoke differential-expression R script using the LLM.

Standalone CLI so it can be invoked as a workflow step. Reads real transcript
IDs from kallisto output and the GTF, plus the sample sheet, then asks the LLM
to produce an R script tailored to the data. If the LLM call fails, a
deterministic template is written instead so the pipeline can still proceed.

The method is DESeq2 unless the request names limma-voom or edgeR and does not
name DESeq2, in which case the script uses the method that was asked for.
Whatever the method, the results table is written to the same path with the
columns ``log2FoldChange``, ``pvalue`` and ``padj``, and the script prints the
method and package versions it used.

Usage::

    python -m flowagent.utils.generate_deseq2_script \\
        --quant-dir results/rna_seq_kallisto/kallisto_quant \\
        --sample-sheet sample_conditions.tsv \\
        --gtf raw_data/reference/annotation.gtf \\
        --txi results/rna_seq_kallisto/deseq2/txi.rds \\
        --out-csv results/rna_seq_kallisto/deseq2/deseq2_results.csv \\
        --prompt "Differential expression between Blank and Pamc3 conditions" \\
        --out scripts/run_deseq2.R
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


# Pull an explicit reference-condition phrase out of the user prompt
# (e.g. "with untreated as the reference", "using healthy controls as
# the reference condition"). Two patterns: "with X as the reference"
# and "using X as the reference [condition]". The captured phrase is
# passed to the LLM verbatim — the LLM resolves it to a factor level
# in the sample sheet (e.g. "healthy controls" -> "Healthy").
_REF_LEVEL_RE = re.compile(
    r"\b(?:with|using)\s+([A-Za-z][\w\- ]{0,40}?)\s+as\s+(?:the\s+)?reference",
    re.I,
)


def _extract_reference_level(user_intent: str) -> Optional[str]:
    m = _REF_LEVEL_RE.search(user_intent or "")
    return m.group(1).strip() if m else None


# Differential-expression methods this step can write a script for, with the
# words in a request that select each. DESeq2 is the default.
_METHOD_WORDS = (
    ("deseq2", re.compile(r"\bdeseq\s*2?\b", re.I)),
    ("limma-voom", re.compile(r"\blimma\b|\bvoom\b", re.I)),
    ("edger", re.compile(r"\bedger\b", re.I)),
)
_METHOD_LABEL = {"deseq2": "DESeq2", "limma-voom": "limma-voom", "edger": "edgeR"}
# Text a generated script must contain to be accepted for each method.
_METHOD_ANCHORS = {"deseq2": ("DESeq", "readRDS"),
                   "limma-voom": ("voom", "readRDS", "log2FoldChange", "padj"),
                   "edger": ("edgeR", "readRDS", "log2FoldChange", "padj")}


def requested_method(user_intent: str) -> str:
    """The method the request asks for: ``deseq2``, ``limma-voom`` or ``edger``.

    DESeq2 unless the request names another supported method and does not name
    DESeq2. A request naming both limma (or voom) and edgeR means the
    limma-voom analysis, which uses edgeR for filtering and normalisation.
    """
    named = [m for m, rx in _METHOD_WORDS if rx.search(user_intent or "")]
    if not named or "deseq2" in named:
        return "deseq2"
    return named[0]


def _read_abundance_tx_ids(quant_dir: Path, limit: int = 10) -> List[str]:
    for sample in sorted(quant_dir.iterdir()):
        abundance = sample / "abundance.tsv"
        if not abundance.is_file():
            continue
        ids: List[str] = []
        with abundance.open() as f:
            next(f, None)  # header
            for line in f:
                tx = line.split("\t", 1)[0].strip()
                if tx:
                    ids.append(tx)
                if len(ids) >= limit:
                    break
        if ids:
            return ids
    return []


def _read_gtf_tx_ids(gtf: Path, limit: int = 10) -> List[str]:
    pattern = re.compile(r'transcript_id "([^"]+)"')
    seen: List[str] = []
    with gtf.open(errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                continue
            m = pattern.search(line)
            if m and m.group(1) not in seen:
                seen.append(m.group(1))
                if len(seen) >= limit:
                    break
    return seen


def _read_sample_sheet(path: Path, max_rows: int = 20) -> Tuple[List[str], List[List[str]]]:
    with path.open() as f:
        reader_lines = [ln.rstrip("\n") for ln in f]
    if not reader_lines:
        return [], []
    header = reader_lines[0].split("\t")
    rows = [ln.split("\t") for ln in reader_lines[1 : 1 + max_rows] if ln.strip()]
    return header, rows


def _fallback_r_script(
    txi_path: str,
    sample_sheet: str,
    out_csv: str,
    *,
    reference_phrase: Optional[str] = None,
    method: str = "deseq2",
) -> str:
    ref_block = ""
    if reference_phrase:
        # Best-effort grep match against factor levels when the LLM is unavailable.
        ref_block = (
            f"._ref_hint <- '{reference_phrase.replace(chr(39), '')}'\n"
            "._lvls <- levels(factor(coldata$condition))\n"
            "._ref <- ._lvls[grep(._ref_hint, ._lvls, ignore.case=TRUE)][1]\n"
            "if (length(._ref) && !is.na(._ref)) "
            "coldata$condition <- relevel(factor(coldata$condition), ref=._ref[1])\n"
        )
    if method != "deseq2":
        return _fallback_counts_script(txi_path, sample_sheet, out_csv, ref_block, method)
    return (
        "# Deterministic fallback — LLM generation unavailable\n"
        "suppressPackageStartupMessages(library(DESeq2))\n"
        f"txi <- readRDS('{txi_path}')\n"
        f"coldata <- read.table('{sample_sheet}', header=TRUE, row.names=1, sep='\\t')\n"
        "coldata$condition <- factor(coldata$condition)\n"
        f"{ref_block}"
        "keep <- intersect(colnames(txi$counts), rownames(coldata))\n"
        "stopifnot(length(keep) >= 2)\n"
        "txi$counts    <- txi$counts[, keep]\n"
        "txi$abundance <- txi$abundance[, keep]\n"
        "txi$length    <- txi$length[, keep]\n"
        "dds <- DESeqDataSetFromTximport(txi, colData=coldata[keep,,drop=FALSE], design=~condition)\n"
        "dds <- DESeq(dds)\n"
        f"write.csv(as.data.frame(results(dds)), '{out_csv}')\n"
        "cat('Differential expression method: DESeq2', as.character(packageVersion('DESeq2')), '\\n')\n"
    )


def _fallback_counts_script(txi_path: str, sample_sheet: str, out_csv: str, ref_block: str, method: str) -> str:
    """Template for limma-voom or edgeR on length-scaled counts from the tximport object.

    The contrast is the last level of ``condition`` against the reference
    level, as ``results(dds)`` gives for DESeq2.
    """
    head = (
        f"# Deterministic fallback ({_METHOD_LABEL[method]}) — LLM generation unavailable\n"
        "suppressPackageStartupMessages({library(edgeR); library(limma); library(tximport)})\n"
        f"txi <- readRDS('{txi_path}')\n"
        f"coldata <- read.table('{sample_sheet}', header=TRUE, row.names=1, sep='\\t')\n"
        "coldata$condition <- factor(coldata$condition)\n"
        f"{ref_block}"
        "keep <- intersect(colnames(txi$counts), rownames(coldata))\n"
        "stopifnot(length(keep) >= 2)\n"
        "coldata <- droplevels(coldata[keep,,drop=FALSE])\n"
        "# Counts scaled for transcript length, so that no gene-length offset is needed.\n"
        "counts <- makeCountsFromAbundance(txi$counts[, keep], txi$abundance[, keep], txi$length[, keep],\n"
        "                                  countsFromAbundance='lengthScaledTPM')\n"
        "design <- model.matrix(~condition, data=coldata)\n"
        "y <- DGEList(counts)\n"
        "y <- y[filterByExpr(y, design), , keep.lib.sizes=FALSE]\n"
        "y <- calcNormFactors(y)\n"
    )
    if method == "limma-voom":
        body = (
            "fit <- eBayes(lmFit(voom(y, design), design))\n"
            "tt <- topTable(fit, coef=ncol(design), number=Inf, sort.by='none')\n"
            "res <- data.frame(baseMean=rowMeans(y$counts[rownames(tt), , drop=FALSE]), log2FoldChange=tt$logFC,\n"
            "                  stat=tt$t, pvalue=tt$P.Value, padj=tt$adj.P.Val, row.names=rownames(tt))\n"
            "method <- paste('limma-voom (limma', packageVersion('limma'), ', edgeR', packageVersion('edgeR'), ')')\n"
        )
    else:
        body = (
            "y <- estimateDisp(y, design)\n"
            "tt <- topTags(glmQLFTest(glmQLFit(y, design), coef=ncol(design)), n=Inf, sort.by='none')$table\n"
            "res <- data.frame(baseMean=rowMeans(y$counts[rownames(tt), , drop=FALSE]), log2FoldChange=tt$logFC,\n"
            "                  stat=tt$F, pvalue=tt$PValue, padj=tt$FDR, row.names=rownames(tt))\n"
            "method <- paste('edgeR quasi-likelihood (edgeR', packageVersion('edgeR'), ')')\n"
        )
    return head + body + (
        f"dir.create(dirname('{out_csv}'), recursive=TRUE, showWarnings=FALSE)\n"
        f"write.csv(res, '{out_csv}')\n"
        "cat('Differential expression method:', method, '\\n')\n"
    )


async def _call_llm(user_prompt: str, system_prompt: str) -> str:
    """Call the configured LLM provider (OpenAI, Anthropic, Google, …)."""
    from flowagent.core.llm import LLMInterface

    llm = LLMInterface()
    return await llm._call_openai(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        timeout=120,
    )


def _strip_code_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        # drop opening fence (with optional language) and trailing fence
        lines = text.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines)
    return text.strip() + "\n"


def _build_llm_prompt(
    *,
    user_intent: str,
    quant_tx_ids: List[str],
    gtf_tx_ids: List[str],
    sample_header: List[str],
    sample_rows: List[List[str]],
    txi_path: str,
    sample_sheet: str,
    out_csv: str,
    method: str = "deseq2",
) -> Tuple[str, str]:
    if method != "deseq2":
        return _build_counts_prompt(
            method=method, user_intent=user_intent, sample_header=sample_header, sample_rows=sample_rows,
            txi_path=txi_path, sample_sheet=sample_sheet, out_csv=out_csv)
    system = (
        "You are a senior RNA-seq analyst. Produce a single, self-contained R "
        "script that runs DESeq2 on a tximport object. The script MUST be "
        "valid R, idempotent, and write results to the CSV path given. "
        "Return ONLY the R script — no markdown, no commentary."
    )
    # Pre-compute strings that contain backslashes so they don't sit inside
    # f-string expression braces — Python < 3.12 rejects `\t` / `\n` literals
    # inside f-string expressions with a SyntaxError at parse time.
    tab = "\t"
    newline = "\n"
    intent = user_intent or "Run DESeq2 differential expression on the available kallisto quantification"
    sample_rows_block = newline.join("  " + tab.join(r) for r in sample_rows)

    # If the user explicitly named a reference condition, lift it to a
    # top-level mandatory constraint. Without this the LLM sometimes
    # picks the contrast direction at random across reps, flipping
    # log2FC signs (gse152418 rep2 vs rep0/1 in the fidelity benchmark).
    ref_phrase = _extract_reference_level(user_intent)
    ref_block = ""
    if ref_phrase:
        ref_block = (
            f"\nREFERENCE-LEVEL CONSTRAINT (mandatory — do not deviate):\n"
            f"  The user explicitly named '{ref_phrase}' as the reference condition.\n"
            f"  Identify the matching factor level in coldata$condition (consult\n"
            f"  the sample-sheet rows below — e.g. 'healthy controls' -> 'Healthy')\n"
            f"  and emit BEFORE building the DESeqDataSet:\n"
            f"      coldata$condition <- relevel(factor(coldata$condition), ref='<level>')\n"
            f"  All log2FoldChange values must reflect <other> / '{ref_phrase}'.\n"
        )

    user = f"""
Task: write an R script at an agreed path. It will be executed via `Rscript`.
{ref_block}
User intent:
  {intent}

Inputs (paths the script must read):
  - tximport RDS: {txi_path}
  - sample sheet (tab-separated, first column is sample_id, has `condition` column): {sample_sheet}

Output:
  - write results to: {out_csv}

Sample sheet header:
  {sample_header}

Sample sheet rows (first {len(sample_rows)}):
{sample_rows_block}

Example transcript IDs from kallisto abundance.tsv (first column):
  {quant_tx_ids}

Example transcript IDs from the reference GTF (transcript_id attribute):
  {gtf_tx_ids}

Requirements:
  1. Use `library(DESeq2)` (suppress startup messages).
  2. `txi <- readRDS(...)`; do NOT rebuild tximport from abundance files.
  3. Read the sample sheet with `sep='\\t'`, `header=TRUE`, `row.names=1`.
  4. Coerce `coldata$condition` to a factor. If the user intent names an
     explicit reference / control (e.g. 'Blank'), use `relevel(..., ref=...)`.
  5. Intersect column names of `txi$counts` with rownames of the sample sheet
     before building the DESeq2 dataset — DO NOT assume they are already aligned.
  6. Handle the kallisto-vs-Ensembl version-suffix mismatch BEFORE calling
     `tximport` would have been relevant — but here we're using a pre-built
     txi, so this concern is already resolved upstream.
  7. `DESeqDataSetFromTximport(txi, colData=..., design=~condition)`.
  8. Run `DESeq()`, write `results(dds)` via `write.csv()` to the output path.
  9. If the user intent names specific levels for the contrast (e.g.
     'Blank vs Pamc3'), pass `contrast=c('condition','Pamc3','Blank')` or
     equivalent to `results()` so log2FC direction matches user intent.
 10. Use `dir.create(dirname(out), recursive=TRUE, showWarnings=FALSE)` to
     ensure the output directory exists before writing.

Return only the R source. No backticks. No explanation.
"""
    return system, user


def _build_counts_prompt(*, method: str, user_intent: str, sample_header: List[str], sample_rows: List[List[str]],
                         txi_path: str, sample_sheet: str, out_csv: str) -> Tuple[str, str]:
    """Prompt for a limma-voom or edgeR script, used when the request names that method."""
    label = _METHOD_LABEL[method]
    system = (
        "You are a senior RNA-seq analyst. Produce a single, self-contained R "
        f"script that runs a {label} differential-expression analysis on a tximport "
        "object. The script MUST be valid R, idempotent, and write results to the "
        "CSV path given. Return ONLY the R script — no markdown, no commentary."
    )
    ref_phrase = _extract_reference_level(user_intent)
    ref_line = (f"  The user named '{ref_phrase}' as the reference condition: find the matching level of\n"
                "  coldata$condition in the sample-sheet rows and relevel() to it before building the design.\n"
                if ref_phrase else "")
    if method == "limma-voom":
        steps = ("DGEList -> filterByExpr -> calcNormFactors -> voom -> lmFit -> eBayes -> topTable(number=Inf)",
                 "log2FoldChange = logFC, pvalue = P.Value, padj = adj.P.Val")
    else:
        steps = ("DGEList -> filterByExpr -> calcNormFactors -> estimateDisp -> glmQLFit -> glmQLFTest -> topTags(n=Inf)",
                 "log2FoldChange = logFC, pvalue = PValue, padj = FDR")
    rows = "\n".join("  " + "\t".join(r) for r in sample_rows)
    user = f"""
Task: write an R script at an agreed path. It will be executed via `Rscript`.

User intent:
  {user_intent}

The user asked for {label}. Use {label}; do NOT use DESeq2.
{ref_line}
Inputs (paths the script must read):
  - tximport RDS (kallisto, gene level; has $counts, $abundance, $length): {txi_path}
  - sample sheet (tab-separated, first column is sample_id, has `condition` column): {sample_sheet}

Output:
  - write results to: {out_csv}

Sample sheet header:
  {sample_header}

Sample sheet rows (first {len(sample_rows)}):
{rows}

Requirements:
  1. Load edgeR, limma and tximport (suppress startup messages).
  2. `txi <- readRDS(...)`; do NOT rebuild tximport from abundance files.
  3. Read the sample sheet with `sep='\\t'`, `header=TRUE`, `row.names=1`; coerce `coldata$condition` to a factor.
  4. Intersect column names of `txi$counts` with rownames of the sample sheet and subset both — do NOT assume they are aligned.
  5. Account for transcript length: use as the count matrix exactly
     `tximport::makeCountsFromAbundance(countsMat=txi$counts, abundanceMat=txi$abundance,
     lengthMat=txi$length, countsFromAbundance='lengthScaledTPM')` (after subsetting the samples).
  6. Design `~condition`. Analysis: {steps[0]}.
  7. If the user intent names the two groups to compare, the fold change must be <other group> over
     <reference group>, matching the user intent.
  8. Write a CSV with `write.csv()` whose row names are the gene IDs and which has columns named exactly
     `log2FoldChange`, `pvalue` and `padj` ({steps[1]}); other columns may be added.
  9. Use `dir.create(dirname(out), recursive=TRUE, showWarnings=FALSE)` before writing.
 10. As the last statement, print one line with `cat()` beginning `Differential expression method:` that
     names the method and the versions of the packages used.

Return only the R source. No backticks. No explanation.
"""
    return system, user


async def _main_async(args: argparse.Namespace) -> int:
    quant_dir = Path(args.quant_dir)
    sample_sheet = Path(args.sample_sheet)
    gtf = Path(args.gtf)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if not quant_dir.is_dir():
        print(f"ERROR: quant-dir not found: {quant_dir}", file=sys.stderr)
        return 2
    if not sample_sheet.is_file():
        print(f"ERROR: sample-sheet not found: {sample_sheet}", file=sys.stderr)
        return 2

    quant_tx_ids = _read_abundance_tx_ids(quant_dir)
    gtf_tx_ids = _read_gtf_tx_ids(gtf) if gtf.is_file() else []
    sample_header, sample_rows = _read_sample_sheet(sample_sheet)

    logger.info(
        "Context gathered: %d abundance tx IDs, %d GTF tx IDs, %d sample rows",
        len(quant_tx_ids), len(gtf_tx_ids), len(sample_rows),
    )

    ref_phrase = _extract_reference_level(args.prompt or "")
    method = requested_method(args.prompt or "")
    logger.info("Differential-expression method: %s", _METHOD_LABEL[method])

    if args.dry_run:
        script = _fallback_r_script(
            args.txi, str(sample_sheet), args.out_csv,
            reference_phrase=ref_phrase, method=method,
        )
        out.write_text(script)
        print(f"Wrote fallback R script to {out} (--dry-run; method: {_METHOD_LABEL[method]})")
        return 0

    system, user = _build_llm_prompt(
        user_intent=args.prompt or "",
        quant_tx_ids=quant_tx_ids,
        gtf_tx_ids=gtf_tx_ids,
        sample_header=sample_header,
        sample_rows=sample_rows,
        txi_path=args.txi,
        sample_sheet=str(sample_sheet),
        out_csv=args.out_csv,
        method=method,
    )

    try:
        raw = await _call_llm(user, system)
        script = _strip_code_fences(raw)
        missing = [a for a in _METHOD_ANCHORS[method] if a not in script]
        if missing or (method != "deseq2" and "DESeq(" in script):
            raise ValueError(
                f"LLM response is not a usable {_METHOD_LABEL[method]} script "
                f"(missing {missing or 'nothing'}); falling back to template"
            )
    except Exception as exc:
        logger.warning("LLM generation failed: %s — writing deterministic fallback", exc)
        script = _fallback_r_script(
            args.txi, str(sample_sheet), args.out_csv,
            reference_phrase=ref_phrase, method=method,
        )

    out.write_text(script)
    print(f"Wrote {out} ({len(script)} bytes; method: {_METHOD_LABEL[method]})")
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(message)s")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--quant-dir", required=True, help="Directory of kallisto per-sample outputs")
    p.add_argument("--sample-sheet", required=True, help="sample_conditions.tsv path")
    p.add_argument("--gtf", required=True, help="Reference GTF (for example tx IDs only)")
    p.add_argument("--txi", required=True, help="Path to tximport RDS (read by the generated script)")
    p.add_argument("--out-csv", required=True, help="Output path the generated script writes results.csv to")
    p.add_argument("--prompt", default="", help="Free-text description of the comparison")
    p.add_argument("--out", required=True, help="Path to write the generated R script")
    p.add_argument("--dry-run", action="store_true", help="Skip LLM, write the deterministic template")
    args = p.parse_args()
    return asyncio.run(_main_async(args))


if __name__ == "__main__":
    sys.exit(main())
