# Workflow Analysis Report
Generated: 2026-12-23 10:44:59
Directory: /home/user/fidelity_claude-opus-5-5_r2/fidelity_runs/encsr000euq_suz12_h1__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 3 samples
- Issues found: 1
- Recommendations: 3

## Critical
**1. MultiQC parsing failure**
```
Error parsing MultiQC data from multiqc_data.json: 'str' object has no attribute 'items'
```
- The parser expected a dictionary at some key but received a string. This is a classic schema mismatch.
- Likely cause: the structure of `multiqc_data.json` differs across MultiQC versions. For example, `report_general_stats_data` changed from a list of dicts to other structures, and some sections store strings or nested lists.
- Consequence: all downstream fields stayed at their empty defaults.

**2. Recommendations are likely spurious**
- The three "Low base quality scores detected" messages were generated even though `sequence_quality` is empty for every sample.
- This pattern suggests the rule triggers on a missing or zero value (e.g., `mean_quality < threshold` where a missing value defaults to 0).
- **Do not act on these recommendations** (e.g., do not apply aggressive trimming) until real Phred scores are checked.

## Significant
**3. Wrong analysis template for the assay**
- The report includes an `expression` block (quantified targets, samples), which is an RNA-seq construct.
- For SUZ12 ChIP-seq, the relevant metrics are absent entirely: peak counts, FRiP, cross-correlation (NSC/RSC), library complexity (NRF, PBC1/PBC2), fingerprint/enrichment, and IDR replicate concordance.

**4. No provenance captured**
- Empty `tool_versions` and `parameters` mean the genome build (hg19 vs GRCh38), aligner, MAPQ filter, and peak caller settings are unknown.

**5. Control sample status unknown**
- ChIP-seq peak calling without a matched input greatly inflates false positives. This matters especially for a factor like SUZ12, whose enrichment is often modest and broad.

---

## 4. Recommendations

## Step 1: Recover the actual QC data (bypass the broken parser)
```bash
cd <workflow_dir>

# Inspect the JSON structure that broke the parser
python -c "import json; d=json.load(open('multiqc_data/multiqc_data.json')); \
print({k: type(v).__name__ for k,v in d.items()})"

# Use the flat-text MultiQC tables instead (more stable across versions)
cat multiqc_data/multiqc_general_stats.txt
cat multiqc_data/multiqc_fastqc.txt

# Or go directly to FastQC outputs
for f in */*_fastqc.zip; do unzip -p "$f" '*/summary.txt'; done
```

Fix the parser to type-check values (`isinstance(v, dict)`) before calling `.items()`, and to report "missing" rather than fall through to the quality-threshold rules.

## Step 2: Re-evaluate base quality with real numbers
- Check per-base quality. Older ENCODE runs often show quality decline toward the 3′ end. Mild decline in 36 bp reads is usually tolerable for alignment.
- Only trim if a substantial share of bases falls below roughly Q20. Over-trimming short reads hurts mappability.

## Step 3: Collect ChIP-seq-appropriate QC
| Metric | Tool | ENCODE guideline (approx.) |
|---|---|---|
| Uniquely mapped reads | samtools flagstat / aligner log | ≥10–20M usable reads per replicate (older standard) |
| NRF | ENCODE pipeline / custom | ≥0.8 acceptable, ≥0.9 ideal |
| PBC1 / PBC2 | ENCODE pipeline | PBC1 ≥0.8, PBC2 ≥3 acceptable |
| NSC / RSC | phantompeakqualtools | NSC >1.05, RSC >0.8 |
| FRiP | featureCounts/bedtools on peaks | ≥1% (often modest for PRC2 components) |
| Replicate concordance | IDR | Check rescue/self-consistency ratios <2 |

## Step 4: Verify design and biology
- Confirm on the ENCODE portal which files are ChIP replicates and identify the matched H1 input control.
- Run a biological sanity check once peaks exist. SUZ12 (a PRC2 core subunit) in H1 hESCs should be enriched at **CpG-island promoters of developmental regulators**, often bivalent (H3K27me3/H3K4me3) loci such as the **HOX clusters**, PAX, SOX, and other homeobox genes. Strong overlap with H3K27me3 domains supports a successful ChIP.
- SUZ12 signal tends to be broader and lower-amplitude than sequence-specific TFs. Consider a broad-peak mode (e.g., MACS2 `--broad`) alongside narrow peaks, and interpret a modest FRiP in that context.

## Step 5: Fix reporting and provenance
- Record tool versions, genome build, and parameters in the metadata block.
- Use a ChIP-seq-specific report template rather than the RNA-seq/expression schema.
- Add guards so that empty inputs produce "data unavailable" warnings instead of QC-failure recommendations.

---

**Bottom line:** This report reflects a broken summarization step, not a characterized dataset. Recover the raw FastQC and alignment outputs, confirm the presence of an input control, compute ChIP-specific QC metrics, and then reassess. The current "low base quality" recommendations should be disregarded until verified.

