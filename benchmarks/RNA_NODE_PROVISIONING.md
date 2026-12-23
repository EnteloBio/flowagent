# R provisioning for the RNA-seq fidelity nodes (frozen list)

Date: 2026-12-23. Decided by the coordinator after the unprovisioned attempt of
`gse60450_mammary_de` stopped in dependency installation (see
`results/fidelity_rna_e56d07e_claude-opus-5-5/gse60450_mammary_de/NOTES.md`).

`setup_fidelity_env.sh` installs no R. FlowAgent installs missing R packages
from source through BiocManager under a fixed 300-second limit, and a node
without libxml2 development files cannot build `XML`/`rtracklayer` at all. The
RNA-seq nodes therefore get prebuilt conda packages, once, before any counted
repeat.

**The list is frozen.** If a later plan names a package outside it and the
300-second install limit ends the run, that run is recorded as failed and
nothing more is installed.

## Command (run verbatim after `bash benchmarks/setup_fidelity_env.sh`)

```bash
export MAMBA_ROOT_PREFIX="$HOME/micromamba"
"$HOME/bin/micromamba" install -y -n fidelity -c conda-forge -c bioconda \
  r-base \
  bioconductor-deseq2 bioconductor-edger bioconductor-limma bioconductor-glimma \
  bioconductor-org.mm.eg.db bioconductor-org.hs.eg.db bioconductor-airway \
  bioconductor-summarizedexperiment \
  bioconductor-tximport bioconductor-rtracklayer bioconductor-rhdf5 \
  bioconductor-genomicfeatures bioconductor-genomicranges bioconductor-tximeta \
  bioconductor-apeglm bioconductor-biomart bioconductor-annotationdbi \
  bioconductor-ensembldb \
  r-readr r-jsonlite r-data.table r-tidyverse r-ggplot2 r-pheatmap r-optparse \
  libxml2
"$HOME/bin/micromamba" run -n fidelity Rscript benchmarks/references/install_r_deps.R
```

`install_r_deps.R` finds every package it wants already present and installs
nothing further (on the first node it had installed BiocManager from CRAN
before the conda `r-biocmanager` build arrived as a dependency).

## History on the first node (CPU node cpu-16c64g)

1. Before the unprovisioned attempt: `r-base`, DESeq2, edgeR, limma, Glimma,
   org.Mm.eg.db, org.Hs.eg.db, airway, SummarizedExperiment (conda), then
   `install_r_deps.R`.
2. The unprovisioned attempt installed `tximport` through BiocManager itself.
3. 2026-12-23 06:45 UTC: the full command above. The conda build of tximport
   replaced the BiocManager copy.

## Versions installed on the first node (`micromamba list -n fidelity`)

```
  bioconductor-airway                      1.30.0        r45hdfd78af_0         bioconda   
  bioconductor-annotationdbi               1.72.0        r45hdfd78af_0         bioconda   
  bioconductor-apeglm                      1.32.0        r45ha27e39d_0         bioconda   
  bioconductor-biomart                     2.66.2        r45hdfd78af_0         bioconda   
  bioconductor-deseq2                      1.50.2        r45ha27e39d_0         bioconda   
  bioconductor-edger                       4.8.2         r45h262fe30_1         bioconda   
  bioconductor-ensembldb                   2.34.0        r45hdfd78af_0         bioconda   
  bioconductor-genomicfeatures             1.62.0        r45hdfd78af_0         bioconda   
  bioconductor-genomicranges               1.62.1        r45h01b2380_0         bioconda   
  bioconductor-glimma                      2.20.0        r45hdfd78af_0         bioconda   
  bioconductor-limma                       3.66.0        r45h01b2380_0         bioconda   
  bioconductor-org.hs.eg.db                3.22.0        r45hdfd78af_0         bioconda   
  bioconductor-org.mm.eg.db                3.22.0        r45hdfd78af_0         bioconda   
  bioconductor-rhdf5                       2.56.1        r45h55fe1e3_0         bioconda   
  bioconductor-rtracklayer                 1.70.1        r45h01b2380_0         bioconda   
  bioconductor-summarizedexperiment        1.40.0        r45hdfd78af_0         bioconda   
  bioconductor-tximeta                     1.28.3        r45hdfd78af_0         bioconda   
  bioconductor-tximport                    1.38.2        r45hdfd78af_0         bioconda   
  kallisto                                 0.52.0        hd638d68_1            bioconda   
  libxml2                                  2.14.6        he62e462_4            conda-forge
  python                                   3.11.17       h5f976f7_1_cpython    conda-forge
  r-base                                   4.5.3         h8df01a0_8            conda-forge
  r-biocmanager                            1.30.28       r45hacb3a79_0         conda-forge
  r-data.table                             1.18.6.1      r45hbd9402d_1         conda-forge
  r-ggplot2                                4.0.5         r45h9cad52b_1         conda-forge
  r-jsonlite                               2.0.0         r45hddc5280_2         conda-forge
  r-optparse                               1.9.1         r45hacb3a79_1         conda-forge
  r-pheatmap                               1.0.13        r45hacb3a79_2         conda-forge
  r-readr                                  2.2.0         r45hfa9885e_1         conda-forge
  r-tidyverse                              2.0.0         r45h9cad52b_4         conda-forge
  sra-tools                                3.4.1         2_linux_64            bioconda   
```

## Second node (CPU node cpu-16c64g, task T-49dc8d79b929, GSE52778)

The command above was run verbatim twice on this node, each time after
`setup_fidelity_env.sh`:

1. 2026-12-23 06:55 UTC, before the first GSE52778 attempt.
2. 2026-12-23 09:21 UTC, after the node's sandbox restarted (about 08:24 UTC)
   and wiped `$HOME`, including the whole micromamba env.

Both builds on this node gave the same versions
(`results/fidelity_rna_e56d07e_claude-opus-5-5/gse52778_dex_de/node2_package_versions.txt`
holds the second build's list). Compared with the first node's list above, every
`bioconductor-*` and `r-*` package version and build string is identical, as are
kallisto 0.52.0, sra-tools 3.4.1 and python 3.11.17. Two entries differ:

| Package | First node | This node (both builds) |
|---|---|---|
| `r-base` | 4.5.3 `h8df01a0_8` | 4.5.2 `h835929b_3` |
| `libxml2` | 2.14.6 `he62e462_4` | 2.14.6 `h26afc86_2` |

The solver chose these on this node; I did not pin or change them, since the
instruction was to run the command verbatim. `install_r_deps.R` installed
nothing further on either build.

## Standard step after provisioning: clean the package cache (coordinator, 2026-12-23)

Run before every RNA-seq repeat on both nodes, after the conda command above:

```bash
MAMBA_ROOT_PREFIX="$HOME/micromamba" "$HOME/bin/micromamba" clean --all -y
```

It removes the download cache under `$HOME/micromamba/pkgs` and nothing a run
reads. Reason: GSE52778 needs about 104 GB at its peak on a 99 GB node disk
(see `results/fidelity_rna_e56d07e_claude-opus-5-5/gse52778_dex_de/NOTES.md`).
First use, on the second node at 13:39:43 UTC during GSE52778 attempt 3: `du`
gave 5.8 GB for the cache, but `df` used space fell only from 60,222 MB to
58,610 MB (1.6 GB), presumably because installed files are hard links into the
cache. kallisto and DESeq2 still loaded afterwards. On this node build 3 also
has `r-jsonlite` 2.1.0 where builds 1 and 2 had 2.0.0.

## First node, rebuild after its sandbox reset (2026-12-23 14:46 to 14:58 UTC)

The first node (CPU node cpu-16c64g, GSE60450 and GSE152418) was reset at about
14:17:26 UTC and lost `$HOME`. Rebuild: `setup_fidelity_env.sh`, the verbatim
conda command above, `install_r_deps.R` (installed nothing).

Run in one go on an empty node, the solver gave `r-base` 4.5.2 `h835929b_3`,
`r-jsonlite` 2.1.0 and `libxml2` `h26afc86_2`, the same drift the second node
saw. To keep this node identical to the build used for GSE60450 rep1 and rep2,
one extra command was run:

```bash
"$HOME/bin/micromamba" install -y -n fidelity -c conda-forge -c bioconda \
  "r-base=4.5.3" "r-jsonlite=2.0.0" "libxml2=2.14.6=he62e462_4"
```

After it, all 31 entries of the version list above (name, version and build
string) match the first build exactly. Side effect of the pin: the solver set
samtools and htslib to 1.24 and openjdk to 17.0.18 (setup had installed
samtools 1.25). Whether the first build had the same side effect was not
recorded. None of these is used by the RNA-seq plans seen so far (kallisto
0.52.0, sra-tools 3.4.1, FastQC 0.13.0, MultiQC 1.35 are unchanged), but
FastQC runs on openjdk. `micromamba clean --all -y` was run afterwards.

## Third node (CPU node cpu-16c64g, task T-14410c984d4b, GSE52778)

2026-12-23 14:50 to 15:01 UTC, on a node booted at about 14:49 UTC:
`setup_fidelity_env.sh`, then the command above verbatim, then
`micromamba clean --all -y` (`df` used space 8,026 MB before, 6,408 MB after;
94,969 MB free). `install_r_deps.R` installed nothing further. Nothing outside
the frozen list was installed.

Full list: `results/fidelity_rna_e56d07e_claude-opus-5-5/gse52778_dex_de/node3_package_versions.txt`.
Against the first node's table above, every `bioconductor-*` entry, kallisto
0.52.0, sra-tools 3.4.1 and python 3.11.17 are identical. Three entries differ,
the same three as the second node's third build:

| Package | First node | This node |
|---|---|---|
| `r-base` | 4.5.3 `h8df01a0_8` | 4.5.2 `h835929b_3` |
| `libxml2` | 2.14.6 `he62e462_4` | 2.14.6 `h26afc86_2` |
| `r-jsonlite` | 2.0.0 `r45hddc5280_2` | 2.1.0 `r45hddc5280_0` |

DESeq2, tximport, rtracklayer and rhdf5 load (with "built under R version
4.5.3" warnings). As on the second node, `bcftools` cannot load after this
command (`libcrypto.so.1.0.0` missing); it was left as is.

The first node was reset again at about 14:59:51 UTC (during the second
GSE152418 attempt) and disappeared from the workspace at about 15:15 UTC. No
node currently holds this environment. `run_rna_replicate.sh` and
`diagnose_gse152418_reset.sh` refuse to start on a machine with less than
50 GB RAM, so they cannot run on the shared workspace machine by accident.

Third node, build 2 (2026-12-23 17:02 to 17:13 UTC, after the sandbox restarted
at about 16:45 UTC and wiped `$HOME`): same three commands. The full list
(`node3_package_versions_build2.txt` beside build 1's) differs from build 1 in
one line: `r-statmod` 1.5.3 build `r45he82626a_1` where build 1 had
`r45he82626a_0`.

## Fourth node (CPU node cpu-16c64g, task T-c206f991bf7c, GSE52778 on `850dbe9`)

2026-12-23 20:49 to 21:00 UTC, on a node booted at about 20:30 UTC:
`setup_fidelity_env.sh`, the command above verbatim, `micromamba clean --all -y`
(6,408 MB used, 94,969 MB free afterwards). `install_r_deps.R` installed
nothing further. Before this, a throwaway env `diag` (sra-tools 3.4.1 only) was
used for the download diagnosis and removed. Full list:
`results/fidelity_rna_850dbe9_claude-opus-5-5/gse52778_dex_de/node4_package_versions.txt`.
It differs from the third node's second build in two pip packages only
(`httpcore2` and `httpx2` 2.18.2 where that build had 2.18.1); every conda
package, including all R and Bioconductor ones, is identical.
