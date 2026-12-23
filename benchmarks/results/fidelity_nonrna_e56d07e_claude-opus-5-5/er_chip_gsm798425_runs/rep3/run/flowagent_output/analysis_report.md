# Workflow Analysis Report
Generated: 2026-12-23 14:35:35
Directory: /home/user/fidelity_claude-opus-5-5_r3/fidelity_runs/er_chip_gsm798425_runs__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 2 samples
- Issues found: 1
- Recommendations: 2

## The report template does not fit this assay
This is an estrogen receptor ChIP-seq experiment. The output schema, however, is RNA-seq oriented (`expression`, `quantified_targets`, `read_distribution`). Even with successful parsing, this template would miss the metrics that matter most for ChIP-seq:

| Metric | Typical target for TF ChIP-seq (ENCODE-style) |
|---|---|
| Uniquely mapped reads | ≥10–20M for a point-source TF |
| FRiP (fraction of reads in peaks) | >1% minimum; ER ChIP often 5–20% |
| NSC / RSC (phantompeakqualtools) | NSC >1.05, RSC >0.8 |
| PCR bottleneck coefficient (PBC1) | >0.8 preferred |
| Non-redundant fraction (NRF) | >0.8 |
| Peak count | ER typically ~5,000–40,000 peaks in MCF-7-type samples |
| Motif enrichment | ERE (estrogen response element) should be top motif; FOXA1/GATA3 often co-enriched |

---

## 3. Issues Found

## Issue 1 (critical): MultiQC parse failure
```
Error parsing MultiQC data from multiqc_data.json: 'str' object has no attribute 'items'
```

**What it means:** The parser expected a dictionary at some key in `multiqc_data.json` and called `.items()` on it, but the value was a string. Common causes:

- **MultiQC version/schema mismatch.** The JSON structure has changed across MultiQC releases (notably around v1.20+). For example, `report_general_stats_data`, `report_saved_raw_data`, or `config_*` fields may be strings, lists, or differently nested compared with what the parser expects.
- **A field holding a string where a dict is expected,** such as a sample entry containing an error message or a serialized value.
- **Partial or failed MultiQC run** that wrote an incomplete or placeholder JSON.

## Issue 2 (high): The recommendations are unsupported by data
The report recommends stricter quality filtering for both samples because of "low base quality scores." However, `sequence_quality` is empty for both samples. **There is no data behind this claim.** It appears to be a default or fallback message triggered by missing values, not a real observation. Treat it as a reporting artifact until verified.

## Issue 3 (moderate): No provenance
`tool_versions` and `parameters` are empty. Without them, the run is not reproducible and alignment/peak-calling settings cannot be audited. Examples include the genome build (hg19 vs hg38), aligner, MAPQ filter, duplicate handling, and MACS2 parameters.

## Issue 4 (moderate): Sample roles are unspecified
Two runs are listed. It is not stated whether they are ChIP + input control, two ChIP replicates, or two sequencing runs of one library. This matters for peak calling, which needs an input/IgG control, and for replicate concordance (IDR).

---

## 4. Recommendations

## Immediate: recover the metrics
1. **Read MultiQC's tabular outputs directly.** They bypass the JSON parser:
```bash
ls <workflow_dir>/multiqc_data/
cat multiqc_data/multiqc_general_stats.txt
cat multiqc_data/multiqc_fastqc.txt
cat multiqc_data/multiqc_bowtie2.txt   # or bwa/samtools equivalents
```
2. **Inspect the raw FastQC output** (`*_fastqc.zip` → `fastqc_data.txt`) to check per-base quality before acting on the "low quality" recommendation.
3. **Fix the parser.** Check the MultiQC version (`multiqc --version`) and add type checks before calling `.items()`, e.g., handle `str`/`list` values and log the offending key. A safer approach is to parse `multiqc_general_stats.txt`.
4. **Rerun MultiQC** if the JSON is malformed or truncated: `multiqc -f <workflow_dir>`.

## Verify the alignment directly
```bash
samtools flagstat SRR1021789.bam
samtools flagstat SRR1021804.bam
samtools view -c -q 30 -F 1804 SRR1021789.bam   # high-quality, non-dup, primary reads
picard MarkDuplicates ...                        # if not already done
```

## Add ChIP-seq-specific QC
- **Strand cross-correlation:** `run_spp.R` (phantompeakqualtools) to get NSC/RSC
- **Library complexity:** NRF, PBC1, PBC2 (ENCODE pipeline or `preseq`)
- **Enrichment:** `deeptools plotFingerprint` with ChIP vs input
- **FRiP:** reads in MACS2 peaks / total mapped reads
- **Biological validation:** HOMER or MEME motif analysis on peak summits (expect ERE). Also check signal at known ER targets such as *GREB1*, *TFF1*, *PGR*, and *XBP1*.
- **Blacklist filtering:** remove ENCODE blacklist regions before downstream analysis

## Fix the workflow and reporting
- Use a ChIP-seq report template and drop the `expression` section.
- Record tool versions, genome build, and all parameters in `metadata`.
- Make reporting failures produce explicit "data unavailable" states rather than default warnings like "low base quality."
- Annotate sample roles (ChIP/input, replicate IDs) in the metadata.

---

## Summary
| Item | Status |
|---|---|
| Data quality | **Unknown.** Metrics not parsed. |
| Root cause | MultiQC JSON schema/type mismatch in the reporting parser |
| "Low base quality" warnings | **Unverified.** Likely an artifact of empty data. |
| Next step | Read `multiqc_data/*.txt` and FastQC/flagstat outputs directly, then add ChIP-specific QC |

No conclusions about the biological or technical quality of this ER ChIP-seq experiment should be drawn until the metrics are recovered.

