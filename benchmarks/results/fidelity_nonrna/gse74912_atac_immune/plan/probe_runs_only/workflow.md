# inferred_sra_atacseq

---

**Prompt:** Download the two paired-end monocyte ATAC-seq runs SRR2920475 and
SRR2920476 from SRA and run a standard ATAC-seq pipeline (bowtie2 +
MACS2 broad-peak-calling) on hg19, producing a high-confidence peak
set.

**Model:** gemini-2.5-flash

**Generated:** 2026-12-21T12:47:01.581076+00:00


## Steps (6 total)

### 1. `create_directories`

Create raw data and results directories for ATAC-seq pipeline.


```bash
mkdir -p raw_data results/atacseq/bams results/atacseq/peaks results/atacseq/fastqc
  results/atacseq/qc
```

### 2. `download_sra_data`

Download FASTQ files for SRR2920475 and SRR2920476 using sra-tools.


**Depends on:** create_directories


```bash
for srr in SRR2920475 SRR2920476; do   if [ ! -f raw_data/${srr}_1.fastq.gz ] || [ ! -f
  raw_data/${srr}_2.fastq.gz ]; then     prefetch ${srr}     fasterq-dump --split-files --threads 4
  -O raw_data ${srr}     gzip -f raw_data/${srr}_1.fastq     gzip -f raw_data/${srr}_2.fastq   fi
  done
```

### 3. `download_hg19_index`

Download and extract pre-computed Bowtie2 hg19 index.


**Depends on:** create_directories


```bash
if [ ! -f raw_data/hg19.rev.1.bt2 ]; then   wget -c -O raw_data/hg19.tar.gz https://genome-
  idx.s3.amazonaws.com/bt/hg19.tar.gz   tar --overwrite -xzf raw_data/hg19.tar.gz -C raw_data   if [
  -d raw_data ]; then     mv raw_data/hg19/* raw_data/     rmdir raw_data/hg19 2>/dev/null || true
  fi   [ -f raw_data/hg19.1.bt2 ] || { echo 'FAIL: Bowtie2 index not found after extraction'; exit
  1; } fi
```

### 4. `align_reads`

Align paired-end reads to hg19 using bowtie2, sort and index BAM files.


**Depends on:** download_sra_data, download_hg19_index


```bash
for srr in SRR2920475 SRR2920476; do   if [ ! -f results/atacseq/bams/${srr}.sorted.bam ]; then
  if ls raw_data/${srr}_1.fastq.gz raw_data/${srr}_2.fastq.gz >/dev/null 2>&1; then       bowtie2 -x
  raw_data/hg19 -p 4 -1 raw_data/${srr}_1.fastq.gz -2 raw_data/${srr}_2.fastq.gz \         |
  samtools view -bS - \         | samtools sort -o results/atacseq/bams/${srr}.sorted.bam -     elif
  [ -f raw_data/${srr}.fastq.gz ]; then       bowtie2 -x raw_data/hg19 -p 4 -U
  raw_data/${srr}.fastq.gz \         | samtools view -bS - \         | samtools sort -o
  results/atacseq/bams/${srr}.sorted.bam -     else       echo 'FAIL: no FASTQ found for '${srr}
  exit 1     fi     samtools index results/atacseq/bams/${srr}.sorted.bam   fi done
```

### 5. `filter_and_merge_bams`

Filter BAM files for quality and proper pairs, then merge replicates.


**Depends on:** align_reads


```bash
if [ ! -f results/atacseq/bams/merged.filtered.bam ]; then   for srr in SRR2920475 SRR2920476;   do
  samtools view -b -q 30 -f 0x2 -F 0x4 -F 0x100 results/atacseq/bams/${srr}.sorted.bam >
  results/atacseq/bams/${srr}.filtered.bam     samtools index
  results/atacseq/bams/${srr}.filtered.bam   done   samtools merge
  results/atacseq/bams/merged.filtered.bam results/atacseq/bams/SRR2920475.filtered.bam
  results/atacseq/bams/SRR2920476.filtered.bam   samtools index
  results/atacseq/bams/merged.filtered.bam fi
```

### 6. `call_peaks`

Call broad peaks on the merged ATAC-seq dataset using MACS3.


**Depends on:** filter_and_merge_bams


```bash
if [ ! -f results/atacseq/peaks/merged_peaks.broadPeak ]; then   macs3 callpeak -t
  results/atacseq/bams/merged.filtered.bam \     -f BAMPE \     -g hs \     -n merged \     --broad
  \     --outdir results/atacseq/peaks fi
```
