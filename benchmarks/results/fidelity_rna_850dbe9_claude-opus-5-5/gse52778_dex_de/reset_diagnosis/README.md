# GSE52778 download command by hand (outside the counted runs)

2026-12-23 20:30 to 20:49 UTC, task T-c206f991bf7c, fresh CPU node `cpu-16c64g`
(booted about 20:30), minimal env: micromamba env `diag` with sra-tools 3.4.1
only; `gzip` 1.13 from the system. Scripts: `benchmarks/diagnose_gse52778_download.sh`
and `benchmarks/diagnose_gse52778_probe_srr.sh`. Work directory `$HOME/diag_gse52778`.

## Result

1. **The node did not reset** during the 18 minutes this took (uptime 18 min at
   20:48:51). This says nothing about the cause of the earlier resets, which
   came 77 to 146 minutes into a run.
2. **SRR1039508: all three commands exit 0.** prefetch 31 s, `fasterq-dump
   --split-files` 34 s (45,871,042 reads written), `gzip` 803 s for the two
   mates. Single-threaded gzip is 92% of the time for this run.
3. **SRR1039513: prefetch exits 0, `fasterq-dump SRR1039513 --split-files`
   exits 1 after 3 s and prints nothing**, on stdout or stderr
   (`SRR1039513.2_fasterq_dump.out` is empty). It leaves an empty
   `fasterq.tmp.*` directory and no FASTQ. Repeated twice with the same result;
   with `-v -L debug` it prints only thread set-up lines before exiting 1.
   Because the plan chains the three commands with `&&`, `gzip` is not reached,
   and this is why the run has a prefetch directory and no FASTQ.
4. The downloaded file is intact: `vdb-validate` reports it consistent, and
   `fastq-dump -X 10 --split-files` on the same file exits 0 and writes ten
   63-base read pairs.
5. **What differs is the archive type** (`archive_type_all_runs.tsv`, from
   `vdb-dump --info` on all 16 runs): SRR1039513 is type `Database`, schema
   `NCBI:align:db:alignment_sorted#1.2.1`, loader `latf-load`; SRR1039508 is
   type `Table`, schema `NCBI:SRA:Illumina:tbl:phred:v2#1.0.4`, loader
   `fastq-load`. Seven runs are `Database`: SRR1039513, 515, 516, 519, 520,
   521, 522. The three that had no FASTQ in the earlier attempts (513, 515, 516)
   are the first three of these.

## What is and is not shown

- Shown by hand: 508 converts, 513 does not, with this command and sra-tools
  3.4.1 on this node.
- Not tested by hand: 515, 516, 519 to 522. That they will also fail is a
  prediction from the archive type. In attempt 4 on `e56d07e` the last monitor
  sample showed `fasterq-dump SRR1039516` as the largest process (373 MB), so
  516 may run for longer than 3 s before it stops.
- Not tested: whether fasterq-dump 3.4.1 fails on these files outside this
  sandbox. I cannot tell whether this belongs to the tool or to the machine.

## Files

`commands.log` (line before and after each command, with exit code, elapsed
seconds, uptime), `<SRR>.<n>_<command>.out` (stdout+stderr, tee'd as written),
`<SRR>.<n>_<command>.files_after.txt`, `probe_SRR1039513.log`,
`archive_type_all_runs.tsv`, `run/monitor.tsv` (one-minute samples).
