# giab_hg002_chr20_bam on AC-openmodels c3f0584 — FlowAgent run notes

Model: gemini-2.5-flash. One replicate. Prompt names the hosted GIAB 60x BAM and asks
for the chr20 reads to be extracted with samtools (`config/fidelity_cases_nonrna.yaml`).
Wall 1357.4 s. No manual intervention. Outcome: **failed at
`download_hg002_bam_subset`; no VCF, nothing scored.**

## What happened (7 steps, all model-generated)

- **download_hg002_bam_subset failed.** The plan downloaded the whole BAM with `curl`
  (126 GB) into a file named `HG002.GRCh38.60x.chr20.bam`, instead of querying the
  chr20 region from the indexed remote file. The transfer was cut three times with
  `curl: (56) ... unexpected eof while reading`; 45.7 GB had arrived when FlowAgent
  gave up. Recovery tried retry flags, then removed resume and restarted.
- **prepare_reference failed three times** at the GATK sequence-dictionary command
  after the reference itself downloaded and indexed. The recovery attempts changed
  Java memory settings. `chr20.dict` already existed from the first pass, and GATK does
  not overwrite an existing dictionary, which is the likely cause; I did not confirm it
  from the GATK error text.
- extract_chr20_and_fastq, align_reads, mark_duplicates and call_variants failed
  because their inputs were missing.

## Attribution

- The dropped connections are a property of this machine's network on long transfers
  (the same error appeared on NCBI metadata queries earlier). A region query against
  the same BAM worked from here: `samtools view -c <url> chr20:1000000-1010000`
  returned 4,024 reads.
- The choice to download 126 GB when the request was for one chromosome is the plan's.
  A remote region query would have needed about 2 to 3 GB and short requests.
- So this run does not test alignment or calling. It shows that with the source URL
  given, the model still chose a download strategy that is impractical here.

Scoring assets are ready for a future run: `benchmarks/score_vcf_fidelity.py` and
`benchmarks/references/giab_hg002_chr20_highconf.bed` (10,192 intervals,
56,916,239 bp).
