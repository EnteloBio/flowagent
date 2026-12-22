# geo_download_and_custom

---

**Prompt:** Download GSE74912 (Corces 2016) and run a standard ATAC-seq
pipeline (bowtie2 + MACS2 broad-peak-calling) on a single
lineage of your choice, producing a high-confidence peak set.

**Model:** gemini-2.5-flash

**Generated:** 2026-12-21T12:46:28.217900+00:00


## Steps (12 total)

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

### 5. `download_reference_genome`

Download human reference genome hg38 FASTA from UCSC


**Depends on:** download_fastq_files


```bash
mkdir -p reference && wget -c -O reference/hg38.fa.gz
  https://hgdownload.cse.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz && gunzip -f
  reference/hg38.fa.gz && [ -s reference/hg38.fa ] || { echo 'FAIL: hg38.fa missing or empty'; exit
  1; }
```

### 6. `build_bowtie2_index`

Build Bowtie2 index for hg38 reference genome


**Depends on:** download_reference_genome


```bash
mkdir -p reference/bowtie2_index && bowtie2-build --threads 4 reference/hg38.fa
  reference/bowtie2_index/hg38 && [ -s reference/bowtie2_index/hg38.1.bt2 ] || { echo 'FAIL: bowtie2
  index build failed'; exit 1; }
```

### 7. `fastqc_analysis`

Run FastQC quality control on raw FASTQ files


**Depends on:** download_fastq_files


```bash
mkdir -p results/custom/fastqc && [ -s raw_data/GSE74912_srr_ids.txt ] || { echo 'FAIL: missing srr
  list'; exit 1; } && export FLOWAGENT_FASTQC_THREADS="${FLOWAGENT_FASTQC_THREADS:-2}";
  PARALLEL="${FLOWAGENT_PARALLEL_SAMPLES:-4}"; xargs -P "$PARALLEL" -I {} bash -c 'set -e; srr={};
  if [ -f raw_data/${srr}_1.fastq.gz ] && [ -f raw_data/${srr}_2.fastq.gz ]; then fastqc -t
  "$FLOWAGENT_FASTQC_THREADS" -o results/custom/fastqc raw_data/${srr}_1.fastq.gz
  raw_data/${srr}_2.fastq.gz; elif [ -f raw_data/${srr}.fastq.gz ]; then fastqc -t
  "$FLOWAGENT_FASTQC_THREADS" -o results/custom/fastqc raw_data/${srr}.fastq.gz; elif [ -f
  raw_data/${srr}_1.fastq.gz ]; then fastqc -t "$FLOWAGENT_FASTQC_THREADS" -o results/custom/fastqc
  raw_data/${srr}_1.fastq.gz; else echo "FAIL: no FASTQ for $srr"; exit 1; fi' <
  raw_data/GSE74912_srr_ids.txt
```

### 8. `bowtie2_alignment`

Align paired-end or single-end reads to hg38 using Bowtie2


**Depends on:** build_bowtie2_index, download_fastq_files


```bash
mkdir -p results/custom/aligned && [ -s raw_data/GSE74912_srr_ids.txt ] || { echo 'FAIL: missing srr
  list'; exit 1; } && export FLOWAGENT_BOWTIE2_THREADS="${FLOWAGENT_BOWTIE2_THREADS:-2}";
  PARALLEL="${FLOWAGENT_PARALLEL_SAMPLES:-4}"; xargs -P "$PARALLEL" -I {} bash -c 'set -e; srr={};
  if [ -f raw_data/${srr}_1.fastq.gz ] && [ -f raw_data/${srr}_2.fastq.gz ]; then bowtie2 -p
  "$FLOWAGENT_BOWTIE2_THREADS" -X 2000 -x reference/bowtie2_index/hg38 -1 raw_data/${srr}_1.fastq.gz
  -2 raw_data/${srr}_2.fastq.gz 2> >(tee -a results/custom/aligned/${srr}_bowtie2.log >&2) |
  samtools view -bS - > results/custom/aligned/${srr}.unsorted.bam; elif [ -f
  raw_data/${srr}.fastq.gz ]; then bowtie2 -p "$FLOWAGENT_BOWTIE2_THREADS" -x
  reference/bowtie2_index/hg38 -U raw_data/${srr}.fastq.gz 2> >(tee -a
  results/custom/aligned/${srr}_bowtie2.log >&2) | samtools view -bS - >
  results/custom/aligned/${srr}.unsorted.bam; elif [ -f raw_data/${srr}_1.fastq.gz ]; then bowtie2
  -p "$FLOWAGENT_BOWTIE2_THREADS" -x reference/bowtie2_index/hg38 -U raw_data/${srr}_1.fastq.gz 2>
  >(tee -a results/custom/aligned/${srr}_bowtie2.log >&2) | samtools view -bS - >
  results/custom/aligned/${srr}.unsorted.bam; else echo "FAIL: no FASTQ for $srr"; exit 1; fi' <
  raw_data/GSE74912_srr_ids.txt
```

### 9. `samtools_process`

Sort, index, and generate stats for aligned BAM files using samtools


**Depends on:** bowtie2_alignment


```bash
mkdir -p results/custom/bams && [ -s raw_data/GSE74912_srr_ids.txt ] || { echo 'FAIL: missing srr
  list'; exit 1; } && export FLOWAGENT_SAMTOOLS_THREADS="${FLOWAGENT_SAMTOOLS_THREADS:-2}";
  PARALLEL="${FLOWAGENT_PARALLEL_SAMPLES:-4}"; xargs -P "$PARALLEL" -I {} bash -c 'set -e; srr={};
  if [ ! -f results/custom/aligned/${srr}.unsorted.bam ]; then echo "FAIL: missing unsorted bam for
  $srr"; exit 1; fi; samtools sort -@ "$FLOWAGENT_SAMTOOLS_THREADS" -o
  results/custom/bams/${srr}.sorted.bam results/custom/aligned/${srr}.unsorted.bam; samtools index
  results/custom/bams/${srr}.sorted.bam; samtools idxstats results/custom/bams/${srr}.sorted.bam >
  results/custom/bams/${srr}.idxstats.txt; samtools flagstat results/custom/bams/${srr}.sorted.bam >
  results/custom/bams/${srr}.flagstat.txt; rm -f results/custom/aligned/${srr}.unsorted.bam' <
  raw_data/GSE74912_srr_ids.txt
```

### 10. `merge_bams`

Merge all sample BAMs into a single combined BAM for robust peak calling


**Depends on:** samtools_process


```bash
mkdir -p results/custom/merged && [ -s raw_data/GSE74912_srr_ids.txt ] || { echo 'FAIL: missing srr
  list'; exit 1; } && find results/custom/bams -name '*.sorted.bam' >
  results/custom/merged/bam_list.txt; [ -s results/custom/merged/bam_list.txt ] || { echo 'FAIL: no
  sorted bams found'; exit 1; } && samtools merge -b results/custom/merged/bam_list.txt
  results/custom/merged/gse74912.merged.bam && samtools index
  results/custom/merged/gse74912.merged.bam && [ -s results/custom/merged/gse74912.merged.bam ] || {
  echo 'FAIL: merge failed'; exit 1; }
```

### 11. `macs3_broad_peak_calling`

Call broad peaks on the merged ATAC-seq dataset using MACS3


**Depends on:** merge_bams


```bash
mkdir -p results/custom/peaks && [ -s results/custom/merged/gse74912.merged.bam ] || { echo 'FAIL:
  missing merged bam'; exit 1; } && macs3 callpeak -t results/custom/merged/gse74912.merged.bam -f
  BAM -g hs --broad --broad-cutoff 0.1 -n gse74912_broad --outdir results/custom/peaks && [ -s
  results/custom/peaks/gse74912_broad.broadPeak ] || { echo 'FAIL: macs3 broad peak calling failed';
  exit 1; }
```

### 12. `multiqc_report`

Generate comprehensive MultiQC report aggregating QC and alignment metrics


**Depends on:** fastqc_analysis, samtools_process, macs3_broad_peak_calling


```bash
mkdir -p results/custom/multiqc && multiqc results/custom -o results/custom/multiqc && [ -s
  results/custom/multiqc/multiqc_report.html ] || { echo 'FAIL: multiqc report not generated'; exit
  1; }
```
