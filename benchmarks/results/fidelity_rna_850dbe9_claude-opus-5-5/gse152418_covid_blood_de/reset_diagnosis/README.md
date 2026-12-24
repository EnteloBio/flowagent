# Reset diagnosis: `fasterq-dump` above 2 threads fails on the CPU node and can reset it

Date: 2026-12-23, 20:30 to 20:56 UTC. Node: CPU node `cpu-16c64g`, kernel string
`4.19.0-gvisor`, checkout `main` at `850dbe9`. Done by hand, outside FlowAgent,
before any counted run. No counted run was started afterwards: the user
cancelled the RNA-seq runs.

## Finding

On one run (SRR12007821, the first run of GSE152418: 315 MB `.sra`, single-end,
101 bp, 10,691,439 spots) on one node, with sra-tools 3.4.1:

- `fasterq-dump --split-files --threads 1`: 3 of 3 tries worked.
- `fasterq-dump --split-files --threads 2`: 3 of 3 tries worked.
- `fasterq-dump --split-files --threads 3` and the default (6 threads, the form
  the generated plans use): 0 of 8 tries worked. Five exited with code 1 after
  about 3 seconds, with empty stderr and no FASTQ. Three were followed by a
  restart of the node's sandbox within seconds to about a minute, which wipes
  `$HOME`.
- `fastq-dump --split-files` (the older tool) worked on its one try.

Per setting: threads 3, 2 tries (1 silent failure, 1 reset); default, 6 tries
(4 silent failures, 2 resets). Every successful conversion wrote the same
3,034,690,020-byte FASTQ. Memory in use was 166 to 168 MB in every log line.
`vdb-validate` reports the `.sra` consistent. The metadata query and `prefetch`
never failed.

## Limits

- One run, one node. Threads 4 and 5 were not tested.
- The earlier RNA-seq agent recorded `fasterq-dump --threads 4 SRR1552444` (a
  GSE60450 run) completing on a different node, and the default command
  converted 12 GSE60450 runs twice and 13 of 16 GSE52778 runs. So the limit may
  depend on the run or the node.
- The mechanism is not known.

## Files

| File | Content |
|---|---|
| `diagnosis.log` | first pass (`benchmarks/diagnose_gse152418_reset.sh`): runinfo, then prefetch, default `fasterq-dump`, gzip for two runs; ends with the note of the first reset |
| `fasterq_dump_probe.tsv` | default try 1 of the thread probe (exit 1); try 2 was running when the node reset at about 20:33 |
| `diagnosis2.log` | second pass (`benchmarks/diagnose_fasterq_dump_reset.sh`): `fastq-dump`, threads 1 and 2 three times each, then default; ends on `BEGIN fqd_default_try1` (reset about 20:45:41) |
| `diagnosis3.log` | third pass (`benchmarks/diagnose_fasterq_dump_threshold.sh`): threads 3; ends on the BEGIN line of try 2 (reset about 20:49:14) |
| `*.err`, `*.out` | stderr and stdout of each try; the failing tries' files are empty |
| `GSE152418_runinfo.csv` | the runinfo table the query returned (68 runs) |

The case's `NOTES.md` one level up has the same result in a table and lists
every node reset on 2026-12-23 across all cases.
