# giab_hg002_chr20 on AC-openmodels 96c100b — FlowAgent run notes

Model: gemini-2.5-flash. One replicate. Same prompt as the `main` run
(`config/fidelity_cases_nonrna.yaml`). Wall time 1695.1 s. No manual intervention.

Outcome: **FlowAgent reported "Workflow completed successfully". The VCF contains
0 variants, because the files used as sequencing reads are not reads.**

## Observed facts

- `raw_data/hg002/HG002_chr20_1.fastq.gz` and `HG002_chr20_2.fastq.gz` are
  byte-identical (md5 `1d42fbb5014b165373aca053f4f24061`, 20,350,590 bytes each).
- Their content is a FASTA of the chr20 reference: first line `>chr20`, then lines of
  50 bases starting with `N`, 1,288,885 lines. They contain no FASTQ records.
- `bwa mem` aligned this as "reads" to the chr20 reference. The duplicate-marked BAM
  has 2 primary and 14 supplementary alignments (`samtools flagstat`).
- `gatk HaplotypeCaller` produced a VCF with a header for sample HG002 and 0 records
  (`candidate.vcf.gz`).
- The truth set has 85,951 chr20 records, so recall is 0. Precision and F1 are
  undefined with no calls. No region restriction or normalisation was applied since
  there is nothing to restrict.

## How it happened (the last point is an inference)

1. The model's plan named three URLs that do not exist: a GRCh38 analysis-set FASTA
   and two "HG002 chr20" FASTQ files on the GIAB FTP site. As on `main`, GIAB hosts no
   chr20-only HG002 FASTQs.
2. The new pre-execution check flagged them and asked the model to repair. Round 1
   replaced the read URLs with two GitHub URLs that also do not exist. Round 2 rewrote
   one more step, after which the check passed.
3. The files then downloaded for both read slots are the same chr20 reference FASTA.
   The saved `workflow.json` still shows the pre-repair commands and `run.log` does not
   print the repaired download command, so the substituted URL is not recorded. The
   likely explanation is that the repair prompt tells the model to use an address
   known to exist, and the only such addresses available for this request are
   reference genomes. This was not confirmed by reading the repaired command.

## What this means

On `main` this case failed loudly at the download step. On this branch the URL check
is satisfied by any URL that exists, regardless of what the file is, and the run
ends with a success status and an empty call set. Nothing in FlowAgent checked that
the read files were FASTQ, that R1 and R2 differed, that any reads aligned, or that
the VCF had records.

Part of the cause is the case prompt, which asks for "reads restricted to chr20".
No such public file exists. A prompt that points at a real HG002 read set or a
hosted BAM to slice would be a fairer test of the alignment and calling steps.

## Steps (7, all model-generated)

create_directories, download_reference_chr20, extract_and_subset_reference,
download_hg002_chr20_fastqs, bwa_align_and_sort, mark_duplicates,
gatk_haplotype_caller. All reported completed.

## Files here

`candidate.vcf.gz`, `run/run.log`, `run/prompt.txt`, `run/flowagent_output/`,
`run/fastq_inspection.txt` (md5 sums, first lines, flagstat).
