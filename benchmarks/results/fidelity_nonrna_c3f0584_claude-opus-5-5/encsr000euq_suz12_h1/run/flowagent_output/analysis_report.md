# Workflow Analysis Report
Generated: 2026-12-21 17:53:37
Directory: /home/user/fidelity_claude/fidelity_runs/encsr000euq_suz12_h1__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 3 samples
- Issues found: 1
- Recommendations: 3

## Immediate: recover the QC data
1. **Inspect the raw MultiQC outputs directly** instead of relying on the JSON parser:
- `multiqc_data/multiqc_general_stats.txt`
- `multiqc_data/multiqc_fastqc.txt`
- Per-sample `*_fastqc/fastqc_data.txt` and `summary.txt`
2. **Fix the parser.** Check the MultiQC version (`multiqc --version`) and adjust the parsing code to handle the current JSON schema. For example, check `isinstance(value, dict)` before calling `.items()`.
3. **Confirm the quality encoding** with FastQC's "Encoding" line. If any file is Illumina 1.5 (Phred+64), convert it (e.g., `seqtk seq -Q64 -V`) or pass the correct flag to the trimmer and aligner (e.g., `--phred64`).
4. **Only after viewing real per-base quality plots**, decide whether trimming is needed. For short reads, prefer light quality trimming (e.g., Q20 with a minimum length of ~25 bp) over aggressive filtering.

## Add ChIP-seq-appropriate QC
Following ENCODE ChIP-seq standards, collect and report:
- **Mapping:** total, uniquely mapped, and MAPQ ≥ 30 read counts. ENCODE recommends ≥ 20M usable fragments per replicate for narrow marks; older datasets often fall short of this.
- **Library complexity:** NRF (target > 0.9), PBC1 (> 0.9), PBC2 (> 3).
- **Enrichment:** strand cross-correlation NSC (> 1.05) and RSC (> 0.8) from phantompeakqualtools, plus FRiP (target ≥ 1%).
- **Reproducibility:** IDR or overlap between replicates.
- **Peak calling:** MACS2 against the matched input control. Given SUZ12's binding pattern, consider running both narrow and `--broad` modes.

## Biological sanity checks once peaks exist
- Enrichment at CpG-island promoters of developmental TFs, such as the HOX clusters, PAX, SOX, and TBX families.
- Strong overlap with H1 H3K27me3 (and EZH2, if available) and with bivalent promoters.
- Little enrichment at highly expressed housekeeping genes.

## Workflow hygiene
- Record tool versions and parameters in the metadata block.
- Make QC parsing fail loudly rather than emitting default recommendations from empty data.
- Document sample roles (ChIP replicate vs. input) in the workflow configuration.

**Bottom line:** These outputs contain no usable quality information, so the dataset cannot be judged good or bad from them. Fix the MultiQC parsing, check the raw FastQC files and quality encoding, and add ChIP-seq-specific metrics before acting on any trimming recommendation or downstream result.

