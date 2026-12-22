# inferred_giab_hg002_chr20

---

**Prompt:** Call germline small variants for the Genome in a Bottle sample
HG002 (NA24385) on chromosome 20 of GRCh38: download Illumina
paired-end reads for HG002 restricted to chr20, align them with
bwa mem, mark duplicates, and call variants with GATK
HaplotypeCaller, producing a VCF of SNPs and indels on chr20.

**Model:** gemini-2.5-flash

**Generated:** 2026-12-21T12:45:03.950352+00:00


## Steps (6 total)

### 1. `create_directories`

Create required working directories for raw data and workflow results.


```bash
mkdir -p raw_data results/hg002_chr20
```

### 2. `download_hg002_data_and_reference`

Download HG002 chr20 paired-end FASTQ reads and human reference chromosome 20.


**Depends on:** create_directories


```bash
wget -c -O raw_data/HG002_chr20_R1.fastq.gz https://ftp-trace.ncbi.nlm.nih.gov/giab/ftp/data/Ashkena
  zimTrio/HG002_NA24385_son/NIST_Illumina_2x150bps/reads/HG002_chr20_R1.fastq.gz && wget -c -O
  raw_data/HG002_chr20_R2.fastq.gz https://ftp-trace.ncbi.nlm.nih.gov/giab/ftp/data/AshkenazimTrio/H
  G002_NA24385_son/NIST_Illumina_2x150bps/reads/HG002_chr20_R2.fastq.gz && wget -c -O
  raw_data/chr20.fa.gz https://api.gdc.cancer.gov/data/00000000-0000-0000-0000-000000000000 || {
  echo 'Using UCSC/NCBI mirror for reference'; python3 -c 'import urllib.request; urllib.request.url
  retrieve("https://hgdownload.cse.ucsc.edu/goldenpath/hg38/chromosomes/chr20.fa.gz",
  "raw_data/chr20.fa.gz")'; }
```

### 3. `prepare_reference`

Decompress reference FASTA and build BWA, samtools, and Picard sequence dictionary indices.


**Depends on:** download_hg002_data_and_reference


```bash
gunzip -f raw_data/chr20.fa.gz && bwa index raw_data/chr20.fa && samtools faidx raw_data/chr20.fa &&
  picard CreateSequenceDictionary -R raw_data/chr20.fa -O raw_data/chr20.dict
```

### 4. `align_reads`

Align paired-end reads to chromosome 20 using bwa mem and sort with samtools.


**Depends on:** prepare_reference


```bash
bwa mem -t 4 -R '@RG\tID:HG002\tSM:HG002\tPL:ILLUMINA\tLB:lib1' raw_data/chr20.fa
  raw_data/HG002_chr20_R1.fastq.gz raw_data/HG002_chr20_R2.fastq.gz | samtools sort -O bam -o
  results/hg002_chr20/HG002_sorted.bam && samtools index results/hg002_chr20/HG002_sorted.bam
```

### 5. `mark_duplicates`

Mark PCR and optical duplicates using Picard MarkDuplicates.


**Depends on:** align_reads


```bash
picard MarkDuplicates I=results/hg002_chr20/HG002_sorted.bam O=results/hg002_chr20/HG002_dedup.bam
  M=results/hg002_chr20/marked_dup_metrics.txt VALIDATION_STRINGENCY=SILENT && samtools index
  results/hg002_chr20/HG002_dedup.bam
```

### 6. `call_variants`

Call germline SNPs and indels using GATK HaplotypeCaller.


**Depends on:** mark_duplicates


```bash
gatk HaplotypeCaller -R raw_data/chr20.fa -I results/hg002_chr20/HG002_dedup.bam -O
  results/hg002_chr20/HG002_chr20.vcf.gz
```
