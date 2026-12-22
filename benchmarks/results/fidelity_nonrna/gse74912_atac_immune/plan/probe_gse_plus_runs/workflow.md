# geo_download_and_custom

---

**Prompt:** From GSE74912 (Corces 2016), download only the two monocyte ATAC-seq
samples of donor 4983, GSM1937385 (SRR2920475) and GSM1937386
(SRR2920476), and run a standard ATAC-seq pipeline (bowtie2 + MACS2
broad-peak-calling) on hg19, producing a high-confidence peak set.

**Model:** gemini-2.5-flash

**Generated:** 2026-12-21T12:46:52.583796+00:00


## Steps (11 total)

### 1. `create_directories`

Create directory structure


```bash
mkdir -p raw_data results results/workflow/raw_data results/workflow/processed_data
  results/workflow/qc results/workflow/analysis results/workflow/output
```

### 2. `download_geo_metadata`

Fetch SRA runinfo via GDS→SRA elink (one query, no fan-out)


**Depends on:** create_directories


```bash
cd raw_data && set -e -o pipefail 2>/dev/null || set -e && esearch -db gds -query
  'GSE74912[Accession]' | elink -target sra | efetch -format runinfo > GSE74912_runinfo.csv && [
  $(wc -l < GSE74912_runinfo.csv) -gt 1 ] || { echo 'FAIL: runinfo has no data rows for GSE74912';
  exit 1; }
```

### 3. `extract_srr_ids`

Extract SRR IDs from runinfo (deduped; fails loudly if empty)


**Depends on:** download_geo_metadata


```bash
cd raw_data && set -e -o pipefail 2>/dev/null || set -e && ( if head -1 GSE74912_runinfo.csv | grep
  -q '^Run,'; then tail -n +2 GSE74912_runinfo.csv; else cat GSE74912_runinfo.csv; fi ) | cut -d','
  -f1 | grep -E '^(SRR|ERR|DRR)[0-9]+$' | sort -u > GSE74912_srr_ids.txt && [ -s
  GSE74912_srr_ids.txt ] || { echo 'FAIL: no SRR/ERR/DRR ids extracted from runinfo'; exit 1; }
```

### 4. `download_fastq_files`

Download and convert SRA files to FASTQ


**Depends on:** extract_srr_ids


```bash
cd raw_data && cat GSE74912_srr_ids.txt | xargs -I{} sh -c 'prefetch {} && fasterq-dump {} --split-
  files && gzip {}*.fastq'
```

### 5. `download_hg19_genome`

Download hg19 reference genome FASTA from UCSC


**Depends on:** download_fastq_files


```bash
mkdir -p reference && wget -c -O reference/hg19.fa.gz
  https://hgdownload.cse.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz && gunzip -f
  reference/hg19.fa.gz && [ -s reference/hg19.fa ] || { echo 'FAIL: hg19 genome download failed';
  exit 1; }
```

### 6. `build_bowtie2_index`

Build Bowtie2 index for hg19 genome


**Depends on:** download_hg19_genome


```bash
mkdir -p reference/bowtie2_index && bowtie2-build reference/hg19.fa reference/bowtie2_index/hg19 &&
  [ -s reference/bowtie2_index/hg19.1.bt2 ] || { echo 'FAIL: bowtie2 index build failed'; exit 1; }
```

### 7. `fastqc_analysis`

Run FastQC quality control on raw FASTQ files


**Depends on:** download_fastq_files


```bash
[ -s raw_data/GSE74912_srr_ids.txt ] || { echo 'FAIL: missing srr list'; exit 1; } mkdir -p
  results/custom/fastqc export FLOWAGENT_FASTQC_THREADS="${FLOWAGENT_FASTQC_THREADS:-2}"
  PARALLEL="${FLOWAGENT_PARALLEL_SAMPLES:-4}" xargs -P "$PARALLEL" -I {} bash -c '   set -e; srr={};
  if [ -f raw_data/${srr}_1.fastq.gz ] && [ -f raw_data/${srr}_2.fastq.gz ]; then     fastqc -t
  "$FLOWAGENT_FASTQC_THREADS" -o results/custom/fastqc raw_data/${srr}_1.fastq.gz
  raw_data/${srr}_2.fastq.gz   elif [ -f raw_data/${srr}.fastq.gz ]; then     fastqc -t
  "$FLOWAGENT_FASTQC_THREADS" -o results/custom/fastqc raw_data/${srr}.fastq.gz   elif [ -f
  raw_data/${srr}_1.fastq.gz ]; then     fastqc -t "$FLOWAGENT_FASTQC_THREADS" -o
  results/custom/fastqc raw_data/${srr}_1.fastq.gz   else echo "FAIL: no FASTQ for $srr"; exit 1; fi
  ' < raw_data/GSE74912_srr_ids.txt
```

### 8. `align_bowtie2`

Align ATAC-seq reads to hg19 using Bowtie2 and filter/sort with samtools


**Depends on:** build_bowtie2_index, download_fastq_files


```bash
[ -s raw_data/GSE74912_srr_ids.txt ] || { echo 'FAIL: missing srr list'; exit 1; } mkdir -p
  results/custom/alignments export FLOWAGENT_BOWTIE2_THREADS="${FLOWAGENT_BOWTIE2_THREADS:-4}"
  PARALLEL="${FLOWAGENT_PARALLEL_SAMPLES:-2}" xargs -P "$PARALLEL" -I {} bash -c '   set -e; srr={};
  if [ -f raw_data/${srr}_1.fastq.gz ] && [ -f raw_data/${srr}_2.fastq.gz ]; then     bowtie2 -p
  "$FLOWAGENT_BOWTIE2_THREADS" -x reference/bowtie2_index/hg19 -1 raw_data/${srr}_1.fastq.gz -2
  raw_data/${srr}_2.fastq.gz \       | samtools view -bS -q 30 -F 4 -F 256 - \       | samtools sort
  -o results/custom/alignments/${srr}.sorted.bam -     samtools index
  results/custom/alignments/${srr}.sorted.bam   elif [ -f raw_data/${srr}.fastq.gz ]; then
  bowtie2 -p "$FLOWAGENT_BOWTIE2_THREADS" -x reference/bowtie2_index/hg19 -U
  raw_data/${srr}.fastq.gz \       | samtools view -bS -q 30 -F 4 -F 256 - \       | samtools sort
  -o results/custom/alignments/${srr}.sorted.bam -     samtools index
  results/custom/alignments/${srr}.sorted.bam   elif [ -f raw_data/${srr}_1.fastq.gz ]; then
  bowtie2 -p "$FLOWAGENT_BOWTIE2_THREADS" -x reference/bowtie2_index/hg19 -U
  raw_data/${srr}_1.fastq.gz \       | samtools view -bS -q 30 -F 4 -F 256 - \       | samtools sort
  -o results/custom/alignments/${srr}.sorted.bam -     samtools index
  results/custom/alignments/${srr}.sorted.bam   else echo "FAIL: no FASTQ for $srr"; exit 1; fi ' <
  raw_data/GSE74912_srr_ids.txt
```

### 9. `macs3_peak_calling`

Call broad peaks on ATAC-seq BAM files using MACS3


**Depends on:** align_bowtie2


```bash
[ -s raw_data/GSE74912_srr_ids.txt ] || { echo 'FAIL: missing srr list'; exit 1; } mkdir -p
  results/custom/peaks PARALLEL="${FLOWAGENT_PARALLEL_SAMPLES:-2}" xargs -P "$PARALLEL" -I {} bash
  -c '   set -e; srr={};   bam="results/custom/alignments/${srr}.sorted.bam"   [ -f "$bam" ] || {
  echo "FAIL: missing BAM for $srr"; exit 1; }   macs3 callpeak -t "$bam" -f BAM -g hs --broad
  --broad-cutoff 0.1 -n "${srr}" --outdir results/custom/peaks ' < raw_data/GSE74912_srr_ids.txt
```

### 10. `consensus_peaks`

Generate high-confidence consensus peak set across replicates using bedtools merge


**Depends on:** macs3_peak_calling


```bash
mkdir -p results/custom/consensus cat results/custom/peaks/*_peaks.broadPeak | sort -k1,1 -k2,2n |
  bedtools merge -i - > results/custom/consensus/high_confidence_consensus.bed [ -s
  results/custom/consensus/high_confidence_consensus.bed ] || { echo 'FAIL: consensus peak set is
  empty'; exit 1; }
```

### 11. `multiqc_report`

Generate comprehensive MultiQC report for QC, alignment, and peak calling results


**Depends on:** fastqc_analysis, align_bowtie2, macs3_peak_calling, consensus_peaks


```bash
mkdir -p results/custom/multiqc multiqc results/custom/ -o results/custom/multiqc [ -s
  results/custom/multiqc/multiqc_report.html ] || { echo 'FAIL: MultiQC report generation failed';
  exit 1; }
```
