# Workflow Analysis Report
Generated: 2026-12-23 15:25:26
Directory: /home/user/fidelity_claude-opus-5-5_r3/fidelity_runs/atac_monocyte_runs__claude-opus-5-5__rep0/flowagent_output/Unnamed_Workflow

## Summary
- Log files analyzed: 0
- QC metrics analyzed: 4 samples
- Issues found: 1
- Recommendations: 4

## Immediate: recover the actual QC data
1. **Check whether the underlying outputs exist** in the workflow directory:
```bash
ls -R <workflow_dir> | grep -Ei "fastqc|multiqc|\.bam|flagstat|narrowPeak"
```
2. **Inspect the MultiQC JSON** to find the key causing the error:
```python
import json
d = json.load(open("multiqc_data.json"))
for k, v in d.items(): print(k, type(v).__name__)
```
Update the parser to type-check before calling `.items()`, for example `if isinstance(v, dict)`.
3. **Read the FastQC results directly** (`*_fastqc/summary.txt` and `fastqc_data.txt`) to confirm or dismiss the low-quality warnings.
4. **Re-run MultiQC** on the full output directory if it covered only some steps.

## Verify the ATAC-seq pipeline steps
5. **Adapter trimming:** ATAC-seq uses Tn5/Nextera adapters (`CTGTCTCTTATACACATCT`). Make sure the trimmer (Trim Galore `--nextera`, cutadapt, or fastp) used the right sequence. Untrimmed Nextera adapters are common with short ATAC fragments.
6. **Alignment:** Generate `samtools flagstat` and `idxstats` for each BAM to get mapping rate and chrM fraction.
7. **Filtering:** Confirm removal of mitochondrial reads, duplicates (Picard or samtools markdup), low-MAPQ reads (for example MAPQ < 30), and blacklisted regions.
8. **ATAC-specific QC:** Compute fragment size distributions (e.g., ATACseqQC or deepTools `bamPEFragmentSize`), TSS enrichment, and FRiP after peak calling (e.g., MACS2 with `--nomodel --shift -100 --extsize 200` or BAMPE mode).

## Reference benchmarks once data are recovered
- Mapping rate above ~80–90%
- TSS enrichment above ~6–7 (ENCODE guidance; acceptable thresholds depend on the annotation)
- FRiP above ~0.2
- A clear nucleosomal ladder in the fragment size distribution

Note that duplication and mitochondrial fractions vary a lot by protocol. Older ATAC-seq protocols often produced high chrM fractions in some cell types.

## Workflow improvements
9. Record tool versions and parameters in the metadata block.
10. Use an ATAC-seq report template, or an established pipeline such as nf-core/atacseq or the ENCODE ATAC-seq pipeline, which produce these metrics by default.
11. Make the report fail loudly when metrics are missing, rather than generating recommendations from empty data.

**Bottom line:** No conclusions about the quality of SRR2920475 or SRR2920476 can be drawn from this output. Fix the MultiQC parsing issue and check the raw FastQC and alignment files first. Then evaluate the samples with ATAC-specific metrics before any downstream analysis such as differential accessibility or motif enrichment.

