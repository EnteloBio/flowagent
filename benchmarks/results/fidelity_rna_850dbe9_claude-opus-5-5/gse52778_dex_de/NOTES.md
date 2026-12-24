# gse52778_dex_de, claude-opus-5-5, main `850dbe9`

2026-12-23, task T-c206f991bf7c, CPU node `cpu-16c64g` (booted about 20:30 UTC).

**There are no repeats and no scores here.** The user cancelled the RNA-seq
runs at about 21:02 UTC, 1.5 minutes into the first counted repeat.

- `reset_diagnosis/`: the plan's download command run by hand, outside the
  counted runs. `fasterq-dump --split-files` (sra-tools 3.4.1, default threads)
  converts SRR1039508 and exits 1 after 3 s with no message on SRR1039513, an
  intact file of archive type `Database`; 7 of the 16 runs are that type. See
  its `README.md` for what was and was not tested. Not tested there: other
  thread counts. On another node the coordinator reports that fasterq-dump
  above 2 threads failed silently or was followed by a sandbox reset on a
  GSE152418 run, so the thread count may matter for these runs too.
- `cancelled_attempt_1/`: cancelled by the user, not a result. No `outcome.json`.
- `node4_package_versions.txt`: the env built for the counted runs
  (`benchmarks/RNA_NODE_PROVISIONING.md`, "Fourth node").
- No node reset occurred on this node (32 minutes of use).

Scripts added: `benchmarks/diagnose_gse52778_download.sh`,
`benchmarks/diagnose_gse52778_probe_srr.sh`, and
`benchmarks/run_clean_replicate_850dbe9.sh` (the `e56d07e` runner with `EXPECT`
changed, which also sets the destination, and one comment line).
