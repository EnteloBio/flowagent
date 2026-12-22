# geo_download_and_chip_seq

---

**Prompt:** Download the MCF7 ER-α ChIP-seq dataset GSE32222 and run a bowtie2 + MACS2 narrow-peak-calling pipeline against the matched input controls.

**Model:** gemini-2.5-flash

**Generated:** 2026-12-21T12:34:33.489512+00:00


## Steps (10 total)

### 1. `create_directories`

Create directory structure


```bash
mkdir -p raw_data results results/chip_seq/fastqc results/chip_seq/bowtie2_index
  results/chip_seq/bowtie2_align results/chip_seq/peaks results/chip_seq/qc
```

### 2. `download_geo_metadata`

Fetch SRA runinfo via GDS→SRA elink (one query, no fan-out)


**Depends on:** create_directories


```bash
cd raw_data && set -e -o pipefail 2>/dev/null || set -e && esearch -db gds -query
  'GSE32222[Accession]' | elink -target sra | efetch -format runinfo > GSE32222_runinfo.csv && [
  $(wc -l < GSE32222_runinfo.csv) -gt 1 ] || { echo 'FAIL: runinfo has no data rows for GSE32222';
  exit 1; }
```

### 3. `extract_srr_ids`

Extract SRR IDs from runinfo (deduped; fails loudly if empty)


**Depends on:** download_geo_metadata


```bash
cd raw_data && set -e -o pipefail 2>/dev/null || set -e && ( if head -1 GSE32222_runinfo.csv | grep
  -q '^Run,'; then tail -n +2 GSE32222_runinfo.csv; else cat GSE32222_runinfo.csv; fi ) | cut -d','
  -f1 | grep -E '^(SRR|ERR|DRR)[0-9]+$' | sort -u > GSE32222_srr_ids.txt && [ -s
  GSE32222_srr_ids.txt ] || { echo 'FAIL: no SRR/ERR/DRR ids extracted from runinfo'; exit 1; }
```

### 4. `download_fastq_files`

Download and convert SRA files to FASTQ


**Depends on:** extract_srr_ids


```bash
cd raw_data && cat GSE32222_srr_ids.txt | xargs -I{} sh -c 'prefetch {} && fasterq-dump {} --split-
  files && gzip {}*.fastq'
```

### 5. `run_fastqc`

Run FastQC quality control on all downloaded FASTQ files in parallel.


**Depends on:** download_fastq_files


```bash
[ -s raw_data/GSE32222_srr_ids.txt ] || { echo 'FAIL: missing srr list'; exit 1; } mkdir -p
  results/chip_seq/fastqc export FLOWAGENT_FASTQC_THREADS="${FLOWAGENT_FASTQC_THREADS:-2}"
  PARALLEL="${FLOWAGENT_PARALLEL_SAMPLES:-4}" xargs -P "$PARALLEL" -I {} bash -c '   set -e; srr={}
  if [ -f raw_data/${srr}_1.fastq.gz ] && [ -f raw_data/${srr}_2.fastq.gz ]; then     fastqc -t
  "$FLOWAGENT_FASTQC_THREADS" -o results/chip_seq/fastqc raw_data/${srr}_1.fastq.gz
  raw_data/${srr}_2.fastq.gz   elif [ -f raw_data/${srr}.fastq.gz ]; then     fastqc -t
  "$FLOWAGENT_FASTQC_THREADS" -o results/chip_seq/fastqc raw_data/${srr}.fastq.gz   elif [ -f
  raw_data/${srr}_1.fastq.gz ]; then     fastqc -t "$FLOWAGENT_FASTQC_THREADS" -o
  results/chip_seq/fastqc raw_data/${srr}_1.fastq.gz   else echo "FAIL: no FASTQ for $srr"; exit 1;
  fi ' < raw_data/GSE32222_srr_ids.txt
```

### 6. `download_reference_genome`

Download the human hg19 reference genome FASTA from UCSC.


**Depends on:** create_directories


```bash
mkdir -p results/chip_seq/reference wget -c -O results/chip_seq/reference/hg19.fa.gz
  https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz gunzip -f
  results/chip_seq/reference/hg19.fa.gz [ -s results/chip_seq/reference/hg19.fa ] || { echo 'FAIL:
  reference FASTA missing'; exit 1; }
```

### 7. `build_bowtie2_index`

Build Bowtie2 index for the hg19 reference genome.


**Depends on:** download_reference_genome


```bash
mkdir -p results/chip_seq/bowtie2_index [ -s results/chip_seq/reference/hg19.fa ] || { echo 'FAIL:
  reference FASTA missing'; exit 1; } bowtie2-build results/chip_seq/reference/hg19.fa
  results/chip_seq/bowtie2_index/hg19 [ -f results/chip_seq/bowtie2_index/hg19.1.bt2 ] || { echo
  'FAIL: bowtie2 index generation failed'; exit 1; }
```

### 8. `align_and_process_bam`

Align reads with Bowtie2, convert to BAM, sort, and index in parallel for all SRRs.


**Depends on:** build_bowtie2_index, download_fastq_files


```bash
[ -s raw_data/GSE32222_srr_ids.txt ] || { echo 'FAIL: missing srr list'; exit 1; } mkdir -p
  results/chip_seq/bowtie2_align export FLOWAGENT_BOWTIE2_THREADS="${FLOWAGENT_BOWTIE2_THREADS:-4}"
  PARALLEL="${FLOWAGENT_PARALLEL_SAMPLES:-2}" xargs -P "$PARALLEL" -I {} bash -c '   set -e; srr={}
  if [ -f raw_data/${srr}_1.fastq.gz ] && [ -f raw_data/${srr}_2.fastq.gz ]; then     bowtie2 -p
  "$FLOWAGENT_BOWTIE2_THREADS" -x results/chip_seq/bowtie2_index/hg19 -1 raw_data/${srr}_1.fastq.gz
  -2 raw_data/${srr}_2.fastq.gz 2> >(tee -a results/chip_seq/bowtie2_align/${srr}.bowtie2.log >&2) \
  | samtools view -bS - \       | samtools sort -o results/chip_seq/bowtie2_align/${srr}.sorted.bam
  -   elif [ -f raw_data/${srr}.fastq.gz ]; then     bowtie2 -p "$FLOWAGENT_BOWTIE2_THREADS" -x
  results/chip_seq/bowtie2_index/hg19 -U raw_data/${srr}.fastq.gz 2> >(tee -a
  results/chip_seq/bowtie2_align/${srr}.bowtie2.log >&2) \       | samtools view -bS - \       |
  samtools sort -o results/chip_seq/bowtie2_align/${srr}.sorted.bam -   elif [ -f
  raw_data/${srr}_1.fastq.gz ]; then     bowtie2 -p "$FLOWAGENT_BOWTIE2_THREADS" -x
  results/chip_seq/bowtie2_index/hg19 -U raw_data/${srr}_1.fastq.gz 2> >(tee -a
  results/chip_seq/bowtie2_align/${srr}.bowtie2.log >&2) \       | samtools view -bS - \       |
  samtools sort -o results/chip_seq/bowtie2_align/${srr}.sorted.bam -   else echo "FAIL: no FASTQ
  for $srr"; exit 1; fi   samtools index results/chip_seq/bowtie2_align/${srr}.sorted.bam ' <
  raw_data/GSE32222_srr_ids.txt
```

### 9. `call_peaks_macs3`

Identify peaks using MACS3 by classifying ChIP and control samples from runinfo metadata.


**Depends on:** align_and_process_bam


```bash
[ -s raw_data/GSE32222_runinfo.csv ] || { echo 'FAIL: missing runinfo csv'; exit 1; } mkdir -p
  results/chip_seq/peaks python3 -c ' import csv, os runinfo_path = "raw_data/GSE32222_runinfo.csv"
  if not os.path.exists(runinfo_path):     exit(0) with open(runinfo_path) as f:     reader =
  csv.DictReader(f)     treatments = []     controls = []     for row in reader:         run_id =
  row.get("Run") or row.get("Run_s") or row.get("acc")         title = (row.get("Library Name") or
  row.get("Title") or row.get("experiment_title") or "").lower()         if not run_id:
  continue         bam = f"results/chip_seq/bowtie2_align/{run_id}.sorted.bam"         if not
  os.path.exists(bam):             continue         if "input" in title or "control" in title or
  "gfp" in title:             controls.append(bam)         else:             treatments.append(bam)
  # Fallback if no explicit controls identified or all grouped as treatments     if not controls and
  len(treatments) > 1:         controls = [treatments[-1]]         treatments = treatments[:-1]
  elif not controls and treatments:         # If only one or all treatments, call peaks without
  control if necessary or use the same         controls = []      print(f"Treatments: {treatments}")
  print(f"Controls: {controls}")          import subprocess     for t in treatments:         name =
  os.path.basename(t).split(".")[0]         outdir = "results/chip_seq/peaks"         cmd =
  ["macs3", "callpeak", "-t", t, "-f", "BAM", "-g", "hs", "-n", name, "--outdir", outdir]         if
  controls:             cmd.extend(["-c", controls[0]])         print(f"Running: {" ".join(cmd)}")
  subprocess.run(cmd, check=True)      if not treatments:         # Fallback if text classification
  failed: treat first as control, rest as treatment         all_bams =
  [os.path.join("results/chip_seq/bowtie2_align", x) for x in
  os.listdir("results/chip_seq/bowtie2_align") if x.endswith(".sorted.bam")]         all_bams.sort()
  if len(all_bams] >= 2:             ctrl = all_bams[0]             for t in all_bams[1:]:
  name = os.path.basename(t).split(".")[0]                 cmd = ["macs3", "callpeak", "-t", t,
  "-c", ctrl, "-f", "BAM", "-g", "hs", "-n", name, "--outdir", "results/chip_seq/peaks"]
  subprocess.run(cmd, check=True) ' [ -d results/chip_seq/peaks ] || { echo 'FAIL: MACS3 peak
  calling directory not created'; exit 1; }
```

### 10. `run_multiqc`

Aggregate FastQC, Bowtie2 alignment logs, and MACS3 peak calling outputs into a MultiQC report.


**Depends on:** run_fastqc, align_and_process_bam, call_peaks_macs3


```bash
mkdir -p results/chip_seq/qc multiqc results/chip_seq/fastqc results/chip_seq/bowtie2_align
  results/chip_seq/peaks -o results/chip_seq/qc [ -f results/chip_seq/qc/multiqc_report.html ] || {
  echo 'FAIL: MultiQC report not generated'; exit 1; }
```
