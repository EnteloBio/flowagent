# gse74912_atac_immune: not run (exceeds node disk)

**Status:** `not_run_exceeds_disk`. No workflow step was executed for this case. Only `flowagent plan` (dry run) was run, model `gemini-2.5-flash`, provider google. Manual interventions: 0. No metrics exist for this case.

## Why it was not run

- Node: 32 vCPU, 119 GB RAM. `df -h` before any work: `/` (holds `$HOME`) 99 GB available, `/tmp` 62 GB (RAM-backed), shared workspace 100 GB.
- Series size, measured from ENA study SRP066100 joined to the GEO sample list (`plan/gse74912_runs_by_celltype.tsv`, produced by `plan/summarize_runs.sh`): 130 runs for 130 GSMs, all paired-end, 570.2 Gbases, 394.2 GB as fastq.gz.
- FlowAgent's fixed GEO builder downloads every run of the series, so the FASTQ alone is about four times the available disk.

## Plan as written (`plan/as_written/`)

12 steps. Read from the plan, not executed.

| # | Step | Origin |
| --- | --- | --- |
| 1 | create_directories | fixed GEO builder |
| 2 | download_geo_metadata | fixed GEO builder |
| 3 | extract_srr_ids | fixed GEO builder |
| 4 | download_fastq_files | fixed GEO builder |
| 5 | download_reference_genome | LLM |
| 6 | build_bowtie2_index | LLM |
| 7 | fastqc_analysis | LLM |
| 8 | bowtie2_alignment | LLM |
| 9 | samtools_process | LLM |
| 10 | merge_bams | LLM |
| 11 | macs3_broad_peak_calling | LLM |
| 12 | multiqc_report | LLM |

Observations from reading the plan:

- **Lineage:** not restricted. Every LLM step iterates over the full series SRR list; step 10 merges all sample BAMs into one file and step 11 calls peaks once on it. The prompt's "single lineage of your choice" is not implemented. The output would be a pooled pan-lineage peak set.
- **Genome build:** hg38 (UCSC `hg38.fa`, index built from scratch). The case and the reference BED are hg19, so a candidate would have needed liftOver before scoring. The planner log reports `build=GRCh38 source=ensembl` while the generated step downloads UCSC hg38.
- **Peak caller:** `macs3`, although the prompt asks for MACS2.
- **Paired-end handling:** `-f BAM` rather than `BAMPE`.
- **Filtering:** no MAPQ filter, no duplicate removal, no chrM removal, no blacklist. Nothing implements "high-confidence" beyond `--broad-cutoff 0.1`.
- **Download step:** serial (`xargs` without `-P`, single-threaded gzip), leaves the `prefetch` cache in place, and does not check that every run produced FASTQ.

## Resource estimates (arithmetic, not measured)

- Disk: roughly 1.3 TB at peak (394 GB fastq.gz, the `.sra` cache of a few hundred GB, per-sample BAMs, and a merged BAM of similar size).
- Wall time: roughly 60 to 80 hours at the plan's 4 samples x 2 threads. About $90 to $120 at $1.46/hr.
- MACS3 on a pooled BAM of several billion reads may also exceed the node's RAM.

## Plan-only probes of reduced prompts

Subset: monocytes, donor 4983, GSM1937385 = SRR2920475 (1.28 Gbases) and GSM1937386 = SRR2920476 (1.16 Gbases); 1.38 GB fastq.gz in total.

- `plan/probe_gse_plus_runs/` (names GSE74912 and the two GSM/SRR): 11 steps, the same 4 fixed-builder steps plus 7 LLM steps. The download is still the whole series: naming the GSE triggers the GEO builder, which ignores the named runs, and the LLM steps loop over all 130 runs. Build is hg19.
- `plan/probe_runs_only/` (names only the two SRR): 6 steps, all LLM-generated through FlowAgent's inferred-download path, no fixed-builder steps. The download is limited to the two runs. Build is hg19 through a prebuilt bowtie2 index. The planned index URL `https://genome-idx.s3.amazonaws.com/bt/hg19.tar.gz` returned HTTP 404 on a HEAD request (`hg19.zip` at the same location returned 200).

The SRR-only prompt was then run end to end as a separate supplementary case; see `../gse74912_atac_monocyte_srr_only/NOTES.md`.

## Environment

Built with `benchmarks/setup_fidelity_env.sh` (micromamba env `fidelity`): bowtie2 2.5.5, samtools 1.25, bedtools 2.31.1, macs2 2.2.9.1, macs3, sra-tools, entrez-direct, fastqc, multiqc, FlowAgent 0.2.0.

## Files

- `plan/run_plan.sh`: wrapper used for the three dry runs.
- `plan/summarize_runs.sh`: series size summary.
- `write_row.py`: writes this case's row to the shared fidelity table.
