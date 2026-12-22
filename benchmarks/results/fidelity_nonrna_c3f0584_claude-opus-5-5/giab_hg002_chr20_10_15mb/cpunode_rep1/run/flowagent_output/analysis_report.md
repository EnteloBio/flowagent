# Workflow Analysis Report
Generated: 2026-12-22 14:09:17
Directory: /home/user/fidelity_cpunode_r1/fidelity_runs/giab_hg002_chr20_10_15mb__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 0 samples
- Issues found: 1
- Recommendations: 0

## Issue 1: MultiQC JSON parsing failure (critical for reporting)
```
Error parsing MultiQC data from multiqc_data.json: 'str' object has no attribute 'items'
```
**Interpretation:** The parser called `.items()` on a value it expected to be a dictionary, but the value was a string. Likely causes:
- **MultiQC version/schema change.** The structure of keys such as `report_general_stats_data`, `report_saved_raw_data`, or `report_plot_data` has changed across MultiQC releases (some moved from dicts to lists, others hold strings or config values). A parser written for one version can break on another.
- **The parser iterates over all top-level keys** and assumes each is a dict. Many top-level entries are strings (e.g., `config_version`, `config_title`, `report_creation_date`).
- **Degenerate MultiQC run.** If MultiQC found no recognized module outputs, the JSON may be minimal or shaped unexpectedly.

## Issue 2: No provenance captured (reproducibility concern)
- `tool_versions: {}` and `parameters: {}` are empty, and the workflow is named `Unnamed_Workflow`.
- For a fidelity/replicate run (`rep0`), missing versions and parameters undermine comparison across replicates.

## Issue 3: Unknown whether the pipeline itself succeeded
- The report gives no evidence about whether alignment, variant calling, or benchmarking completed. The parsing error may be hiding a successful run, or the upstream steps may have failed and left MultiQC with nothing to summarize.

## Issue 4: Report template does not fit the analysis type
- The template has expression fields but no variant-calling fields (variant counts, Ti/Tv, hap.py results, coverage).

## 4. Recommendations

## A. Verify what actually exists (first step)
```bash
cd /home/user/fidelity_cpunode_r1/fidelity_runs/giab_hg002_chr20_10_15mb__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow
find . -type f \( -name "*.bam" -o -name "*.cram" -o -name "*.vcf.gz" -o -name "*.log" \
-o -name "*flagstat*" -o -name "*.summary.csv" -o -name "multiqc*" \) -exec ls -lh {} \;
```
Check for non-zero-size BAM and VCF files, and look for errors in the step logs.

## B. Diagnose the MultiQC JSON
```python
import json
d = json.load(open("multiqc_data/multiqc_data.json"))
print(d.get("config_version"))
for k, v in d.items():
print(f"{k:40s} {type(v).__name__}")
```
- Fix the parser to iterate only over the expected keys, and to check `isinstance(v, dict)` (or handle lists) before calling `.items()`.
- Pin the MultiQC version in the workflow environment.
- Alternatively, parse the flat files directly: `multiqc_data/multiqc_general_stats.txt` and the per-tool `multiqc_*.txt` tables.

## C. Compute key metrics directly, bypassing the report
```bash
samtools flagstat sample.bam                       # mapping / pairing / duplicates
samtools stats sample.bam | grep ^SN               # insert size, error rate
mosdepth -b chr20:10000000-15000000 out sample.bam # coverage in target region
bcftools stats calls.vcf.gz | grep -E "^SN|^TSTV"  # variant counts, Ti/Tv
```

## D. Benchmark against GIAB truth (the main purpose of an HG002 run)
```bash
hap.py HG002_GRCh38_v4.2.1_benchmark.vcf.gz calls.vcf.gz \
-f HG002_GRCh38_v4.2.1_benchmark.bed \
-T region_chr20_10_15mb.bed \
-r GRCh38.fa -o happy_out --engine vcfeval
```
- Intersect the high-confidence BED with the chr20:10–15 Mb window. Otherwise recall will be badly underestimated because the truth set covers the whole genome.
- Confirm that the reference build (GRCh37 vs GRCh38) and contig naming (`chr20` vs `20`) match across the reads, the reference, and the truth set.

## E. Improve the reporting layer
- Add a variant-calling profile to the report template: coverage, variant counts, Ti/Tv, het/hom ratio, and hap.py precision/recall/F1 for SNPs and indels.
- Capture tool versions (e.g., `bwa`, `samtools`, `gatk`/`deepvariant`, `multiqc --version`) and all parameters in the metadata.
- Treat parsing failures as **errors that fail the report loudly**, not as a mostly empty "successful" report. This matters for a fidelity benchmark, where silent empty outputs could be mistaken for a clean run.

## F. For replicate/fidelity comparison
- Once metrics are recovered, compare `rep0` against the other replicates on hap.py F1, variant counts, and VCF concordance (`bcftools isec`). That gives a direct measure of run-to-run reproducibility.

---

**Bottom line:** This output contains no analyzable results. The MultiQC parsing step failed, so this run cannot be called successful or failed yet. Inspect the raw outputs directly (BAM, VCF, logs), fix or bypass the MultiQC parser, and run hap.py benchmarking against the GIAB HG002 truth set restricted to chr20:10–15 Mb to get a meaningful quality assessment.

