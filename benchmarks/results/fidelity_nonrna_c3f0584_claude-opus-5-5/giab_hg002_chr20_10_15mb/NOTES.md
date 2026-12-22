# giab_hg002_chr20_10_15mb, claude-opus-5-5 on AC-openmodels c3f0584 — run notes

One replicate. Prompt in `config/fidelity_cases_nonrna.yaml`: names the hosted GIAB
60x BAM, the region chr20:10,000,000-15,000,000, and says to query the region
remotely.

Outcome: **the run as generated failed at alignment on this machine. With one
operator change (bwa threads 8 to 4) the same plan completed and its calls match
the GIAB truth set closely.** Recorded as `completed_with_manual_intervention`.

## Run as generated (`run_as_generated/`), wall 423.6 s

13 steps, all model-generated. Steps 1 to 7 worked: chr20 reference downloaded and
indexed, the remote BAM queried by region (198 MB, not the 126 GB file), reads
converted to paired FASTQ (1,067,715 pairs).

`bwa_mem_align` then failed: `bwa mem -t 8` exited with a segmentation fault (exit
139) after the first batch, leaving `samtools sort` with empty input. FlowAgent's
recovery proposed no patch, stating that bwa left no diagnostic. The five steps
after it failed for lack of input.

## Cause of the alignment failure: this environment

Reproduced outside FlowAgent on the same files and index:

| Command | Result |
|---|---|
| `bwa mem -t 8 ... \| samtools sort -@ 4` | bwa exit 139, no output |
| `bwa mem -t 4 ... \| samtools sort -@ 4` | success, 194 MB BAM |
| `bwa mem -t 2 ...` | success, 2,137,653 alignments |

So bwa 0.7.19 crashes at 8 threads in this sandbox, on an 8 vCPU machine. The
generated command is ordinary and would be expected to work elsewhere; I have not
tested another machine.

## Resumed run (`run_resumed_4_threads/`), wall about 6.7 min

One edit to the plan: `bwa mem -t 8` changed to `-t 4` (`workflow_t4.json`). Run with
`flowagent run --resume`; FlowAgent re-executed all 13 steps. Two steps failed once
and were repaired by FlowAgent's recovery (a `grep` pipeline tripping `pipefail`,
and a FastQC flag). All 13 steps then completed.

## Checks before scoring

- VCF sample is `HG002`; contig `chr20`; 7,854 records, positions 10,002,077 to
  14,998,573.
- 2,137,654 alignments, 20,297 duplicates; mean depth 58.2x over a 100 kb test window.
- SNP Ti/Tv 2.14.

## Metrics (`metrics.json`, `benchmarks/score_vcf_fidelity.py`)

Restricted to the GIAB v4.2.1 high-confidence regions inside the window
(`references/giab_hg002_chr20_10-15Mb_highconf.bed`, 621 intervals), both sets
split to biallelic and left-normalised, matched on (chrom, pos, ref, alt).

| | Candidate | Truth | Precision | Recall | F1 |
|---|---|---|---|---|---|
| All | 7,120 | 7,119 | 0.9972 | 0.9973 | 0.9973 |
| SNPs | 6,049 | 6,044 | 0.9967 | 0.9975 | 0.9971 |
| Indels | 1,071 | 1,075 | 1.0000 | 0.9963 | 0.9981 |

For comparison, the repo's `compare_vcf` on the same window with no region
restriction or normalisation gives precision 0.913, recall 0.996, F1 0.953; the
difference is 696 calls outside the high-confidence regions.

## Limits on what this shows

- **Allele-level match only.** Genotype (het/hom) is not compared, so these numbers
  are higher than a genotype-aware comparison such as hap.py would give.
- **The reads are not independent of the truth set.** GIAB built the HG002 benchmark
  partly from this same 300x Illumina dataset, so high agreement is expected.
- **5 Mb of one chromosome**, chosen for download size, not sampled at random.
- **One run, and it needed an operator change to complete here.**
- **The prompt is prescriptive.** It names the file, the region, the access method
  and the tools. The model's contribution is the commands, not the choice of data
  or method.
