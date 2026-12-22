# gse74912_atac_monocyte_srr_only: failed (supplementary case)

This is a supplementary case, separate from the benchmark case `gse74912_atac_immune`, which could not run on the node (see `../gse74912_atac_immune/NOTES.md`). The prompt (`prompt.txt`) names two monocyte ATAC-seq runs of GSE74912 donor 4983 by SRR accession only (SRR2920475, SRR2920476; 2.44 Gbases together) and asks for hg19. It does not mention the GSE, because any prompt naming the GSE makes FlowAgent plan a download of all 130 runs.

**Result:** `run_status = failed`, `failed_step = download_hg19_index`. No FASTQ, BAM or peak file was produced, so there is no candidate peak set and no metrics. One run, no retry.

## What ran

- Command: `flowagent prompt --workflow --non-interactive --model gemini-2.5-flash "<prompt>"`, `LLM_PROVIDER=google`, in a fresh node-local directory (`run_flowagent.sh`).
- Started 2026-12-21 12:48:54 UTC. Terminated by hand at 13:30:36 UTC, 2502 s (41.7 min) after start. The last log line and the last file written are both from 12:49:07.
- Plan actually executed (`workflow.json`): 6 steps, all LLM-generated through FlowAgent's inferred-download path. No fixed-builder steps. This plan was regenerated for the run and differs from the earlier dry-run probe.

| # | Step | Origin | Outcome |
| --- | --- | --- | --- |
| 1 | create_directories | LLM | succeeded |
| 2 | download_sra_data | LLM | no output; see below |
| 3 | download_hg19_index | LLM | hung, killed by hand |
| 4 | align_reads | LLM | not reached |
| 5 | call_peaks | LLM | not reached |
| 6 | consensus_peaks | LLM | not reached |

FlowAgent recovery: none observed. The log has no retry or recovery line.

## The failure

`download_hg19_index` ran `wget -c` on a model-written URL, `https://igenomes.illumina.com.s3-website-us-east-1.amazonaws.com/Homo_sapiens/UCSC/hg19/Homo_sapiens_UCSC_hg19.tar.gz`. The host did not accept the connection: the output file stayed at 0 bytes for 41 minutes, and an independent `curl` to the same URL timed out on connect after 15 s. FlowAgent applied no timeout to the step, so the run would not have ended by itself in a reasonable time.

## download_sra_data

The log shows `Executing step: download_sra_data` at 12:49:07 and nothing further for it: no process, no SRR directory, no FASTQ, and no completion or failure line. The planned command has a shell syntax error: the `for` loop is closed with `dn` instead of `done`, and `bash -n` on the saved command reports `syntax error: unexpected end of file` (checked after the run, syntax check only, nothing executed). That is the likely reason the step produced nothing, but the failure event itself is not in the log, so this is an inference. The command also passes `--gzip` to `fasterq-dump`, which that tool does not accept.

Whether `fasterq-dump` works on this node is unknown, since it never ran here. The plan-time log line "Command validator found 4 issue(s) on inferred-download plan but retry is disabled" shows FlowAgent detected problems in this plan and did not act on them.

## Manual interventions: 1

1. Killed the hung FlowAgent process tree (python, bash, wget) 41.7 min after start, on the coordinator's instruction. The wrapper recorded exit code 143.

Nothing in FlowAgent's plan or commands was edited.

## Code version

The repository working tree was switched from `main` (ff6440f) to the content of branch `AC-openmodels` at about 13:25 UTC, while this process was still alive (FlowAgent is an editable install; `flowagent/core/*.py` mtimes are 13:25:17 to 13:25:18). The process started at 12:48:54 and everything it logged happened by 12:49:07, so all observed behaviour ran on `main` ff6440f. Between 13:25 and the kill at 13:30:36 the process was only waiting on `wget` and logged nothing.

## Scoring

Not performed: no candidate exists. Had peaks been produced, recall against `references/gse74912_corces_consensus.bed` would have been bounded well below 1, because that reference is a consensus across all lineages and this case covers one cell type; precision would have been the informative number.

## Environment

Node: 32 vCPU, 119 GB RAM, 99 GB local disk. Env `fidelity` from `benchmarks/setup_fidelity_env.sh`: bowtie2 2.5.5, samtools 1.25, bedtools 2.31.1, macs2 2.2.9.1, macs3 3.0.4, wget 1.21.4, sra-tools, FlowAgent 0.2.0. No tool was installed beyond the setup script.

## Files

`prompt.txt`, `run_flowagent.sh`, `run.log`, `workflow.json` (executed plan), `flowagent_state/` (step completion markers), `t_start`, `t_kill`, `rc`, `write_row.py` (writes this case's row to the shared fidelity table).
