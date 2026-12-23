# Workflow Analysis Report
Generated: 2026-12-23 09:46:19
Directory: /home/user/fidelity_claude-opus-5-5_r1/fidelity_runs/atac_monocyte_runs__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 4 samples
- Issues found: 1
- Recommendations: 4

## Issue 1 (Critical): MultiQC parsing failure
```
Error parsing MultiQC data from multiqc_data.json: 'str' object has no attribute 'items'
```
**Interpretation:** The parser called `.items()` on a value it assumed was a dictionary but which is actually a string. Common causes:
- **MultiQC version change.** The JSON schema differs across MultiQC versions. In v1.20+, `report_general_stats_data` and `report_saved_raw_data` structures changed, and some keys hold strings or lists.
- **Iterating over the wrong level.** For example, the code may loop over top-level keys like `config_*` or `report_title`, which are strings, as if they were per-sample dictionaries.
- `report_general_stats_data` is a **list** of dicts, one per module, not a single dict.

**Impact:** All downstream fields are empty.

## Issue 2 (High): Recommendations are likely false positives
All four FASTQs are flagged for "low base quality," yet `sequence_quality` is empty for every file. The quality check most likely compares a missing value (e.g., defaulting to 0 or `None`) against a threshold and fails. **Do not re-trim or filter the data based on these messages.** Verify against the raw FastQC HTML/`fastqc_data.txt` first.

## Issue 3 (Medium): No provenance captured
`tool_versions` and `parameters` are empty. This prevents reproducibility and makes debugging the parser harder, because the MultiQC version is unknown.

## Issue 4 (Medium): Template mismatch for ATAC-seq
The report schema lacks ATAC-specific QC: fragment size, TSS enrichment, FRiP, chrM fraction, peak calls, and blacklist filtering. Even after the parser is fixed, the report would miss the metrics that matter most for chromatin accessibility data.

## Issue 5 (Low): Warnings list is empty despite a critical error
The parse failure should also surface as a warning or failure state rather than allowing auto-generated recommendations to proceed.

---

## 4. Recommendations

## Immediate: fix the reporting
1. **Inspect the JSON directly:**
```bash
multiqc --version
python -c "import json; d=json.load(open('multiqc_data/multiqc_data.json')); print({k: type(v).__name__ for k,v in d.items()})"
```
2. **Patch the parser defensively**, for example:
```python
gs = data.get("report_general_stats_data", [])
if isinstance(gs, dict):
gs = [gs]
for module_block in gs:
if not isinstance(module_block, dict):
continue
for sample, metrics in module_block.items():
if isinstance(metrics, dict):
...
```
As an alternative, parse the flat TSVs in `multiqc_data/` (e.g., `multiqc_fastqc.txt`, `multiqc_general_stats.txt`), which are more stable across versions.
3. **Suppress recommendations when the input data is missing.** Thresholds should only fire on actual numeric values.
4. **Record tool versions and parameters**, e.g., using `multiqc_software_versions.txt` or a versions YAML.

## Verify the actual data quality manually in the meantime
- Open the FastQC HTML reports for each of the 4 FASTQs. Check per-base quality, adapter content, and duplication.
- For ATAC-seq, expect **Nextera/Tn5 adapter read-through** (`CTGTCTCTTATACACATCT`) because of short nucleosome-free fragments. Trim it with Trimmomatic/cutadapt/fastp if present.

## Add ATAC-specific QC to the workflow
- **Alignment:** Bowtie2 with `--very-sensitive -X 2000`, then filter MAPQ ≥30 and proper pairs.
- **Post-alignment filtering:** remove chrM reads, PCR duplicates (Picard/samtools markdup), and ENCODE blacklist regions.
- **Fragment size distribution:** use Picard `CollectInsertSizeMetrics` or deepTools `bamPEFragmentSize`, and confirm nucleosomal periodicity.
- **TSS enrichment:** use ATACseqQC, deepTools `computeMatrix`/`plotProfile`, or the ENCODE pipeline.
- **Peak calling:** MACS2/MACS3 (`-f BAMPE` or a shift/extend strategy) or Genrich. Then compute FRiP.
- **Replicate concordance:** IDR, or deepTools `multiBamSummary` + `plotCorrelation` between SRR2920475 and SRR2920476.
- **Monocyte-specific sanity check:** confirm accessible peaks at monocyte marker loci (e.g., *CD14*, *LYZ*, *SPI1/PU.1*, *CSF1R*, *ITGAM*). Run motif enrichment (HOMER/chromVAR), where PU.1/ETS, CEBP, and AP-1 motifs are expected to be enriched.

## Re-run reporting
After the fixes, regenerate the report and reassess against the metric table in Section 2. Only then should any QC-driven decisions (re-trimming, excluding samples, or re-sequencing) be made.

---

**Bottom line:** The workflow's outputs are uninformative because of a parser bug, not because of demonstrated data problems. The "low quality" flags should be treated as unreliable. The priority is to fix the MultiQC parsing, then extend the QC to cover ATAC-seq-specific metrics, especially fragment size, TSS enrichment, chrM fraction, and FRiP.

