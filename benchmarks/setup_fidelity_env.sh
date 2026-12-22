#!/usr/bin/env bash
# Build the tool environment for the ChIP-seq / ATAC-seq / variant-calling
# fidelity cases. Installs micromamba and the env on the node-local disk
# ($HOME), then installs FlowAgent in editable mode from the repo root.
#
# Usage (from the repo root):  bash benchmarks/setup_fidelity_env.sh
set -euo pipefail

export MAMBA_ROOT_PREFIX="$HOME/micromamba"
MM="$HOME/bin/micromamba"

if [ ! -x "$MM" ]; then
  mkdir -p "$HOME/bin"
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xj -C "$HOME" bin/micromamba
fi

"$MM" create -y -n fidelity -c conda-forge -c bioconda \
  python=3.11 pip \
  bowtie2 bwa samtools htslib bcftools bedtools \
  macs2 macs3 gatk4 picard fastqc multiqc trim-galore fastp \
  sra-tools entrez-direct kallisto pigz

"$MM" run -n fidelity pip install -e . pandas scipy

# FlowAgent's dependency manager shells out to `conda install ...` for any
# tool its plan names that is missing. Expose micromamba under that name
# inside the env so that path works as it does on a standard conda setup.
ENV_BIN="$MAMBA_ROOT_PREFIX/envs/fidelity/bin"
printf '#!/bin/sh\nexec "%s" "$@"\n' "$MM" > "$ENV_BIN/conda"
chmod +x "$ENV_BIN/conda"

echo "== versions =="
"$MM" run -n fidelity bash -c '
  bowtie2 --version | head -1; bwa 2>&1 | grep -i version;
  samtools --version | head -1; bcftools --version | head -1;
  bedtools --version; macs2 --version; gatk --version 2>/dev/null | head -1;
  fasterq-dump --version | tail -1; flowagent --help | head -3'
