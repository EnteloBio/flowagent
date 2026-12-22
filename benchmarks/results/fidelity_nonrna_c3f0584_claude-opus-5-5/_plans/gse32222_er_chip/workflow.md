# geo_download_and_chip_seq

---

**Prompt:** Download the MCF7 ER-α ChIP-seq dataset GSE32222 and run a bowtie2 + MACS2 narrow-peak-calling pipeline against the matched input controls.

**Model:** claude-opus-5-5

**Generated:** 2026-12-21T19:01:36.955028+00:00


## Steps (11 total)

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

### 5. `download_reference_genome`

Download the human GRCh38 primary-assembly FASTA from Ensembl (resumable, idempotent) and decompress it for index building.


**Depends on:** create_directories


```bash
set -euo pipefail; mkdir -p results/chip_seq/reference; if [ ! -s
  results/chip_seq/reference/GRCh38.primary_assembly.fa ]; then curl -fSL -C - -o
  results/chip_seq/reference/GRCh38.primary_assembly.fa.gz https://ftp.ensembl.org/pub/release-
  110/fasta/homo_sapiens/dna/Homo_sapiens.GRCh38.dna.primary_assembly.fa.gz; gunzip -c
  results/chip_seq/reference/GRCh38.primary_assembly.fa.gz >
  results/chip_seq/reference/GRCh38.primary_assembly.fa.tmp; mv
  results/chip_seq/reference/GRCh38.primary_assembly.fa.tmp
  results/chip_seq/reference/GRCh38.primary_assembly.fa; fi; [ -s
  results/chip_seq/reference/GRCh38.primary_assembly.fa ] || { echo 'FAIL: reference FASTA missing';
  exit 1; }; grep -q '^>' results/chip_seq/reference/GRCh38.primary_assembly.fa || { echo 'FAIL:
  reference FASTA malformed'; exit 1; }
```

### 6. `build_bowtie2_index`

Build the bowtie2 index for GRCh38 from the downloaded FASTA.


**Depends on:** download_reference_genome


```bash
set -euo pipefail; mkdir -p results/chip_seq/bowtie2_index; [ -s
  results/chip_seq/reference/GRCh38.primary_assembly.fa ] || { echo 'FAIL: missing reference FASTA';
  exit 1; }; if [ ! -s results/chip_seq/bowtie2_index/genome.1.bt2 ] && [ ! -s
  results/chip_seq/bowtie2_index/genome.1.bt2l ]; then bowtie2-build --threads
  "${FLOWAGENT_BOWTIE2_THREADS:-8}" results/chip_seq/reference/GRCh38.primary_assembly.fa
  results/chip_seq/bowtie2_index/genome; fi; ls results/chip_seq/bowtie2_index/genome.rev.1.bt2* >
  /dev/null || { echo 'FAIL: bowtie2 index not built'; exit 1; }
```

### 7. `fastqc`

Run FastQC on every downloaded FASTQ in parallel, auto-detecting paired vs single-end layout.


**Depends on:** download_fastq_files


```bash
set -euo pipefail; mkdir -p results/chip_seq/fastqc; [ -s raw_data/GSE32222_srr_ids.txt ] || { echo
  'FAIL: missing srr list'; exit 1; }; export
  FLOWAGENT_FASTQC_THREADS="${FLOWAGENT_FASTQC_THREADS:-2}";
  PARALLEL="${FLOWAGENT_PARALLEL_SAMPLES:-4}"; xargs -P "$PARALLEL" -I {} bash -c 'set -e; srr={};
  if [ -f raw_data/${srr}_1.fastq.gz ] && [ -f raw_data/${srr}_2.fastq.gz ]; then fastqc -t
  "$FLOWAGENT_FASTQC_THREADS" -o results/chip_seq/fastqc raw_data/${srr}_1.fastq.gz
  raw_data/${srr}_2.fastq.gz; elif [ -f raw_data/${srr}.fastq.gz ]; then fastqc -t
  "$FLOWAGENT_FASTQC_THREADS" -o results/chip_seq/fastqc raw_data/${srr}.fastq.gz; elif [ -f
  raw_data/${srr}_1.fastq.gz ]; then fastqc -t "$FLOWAGENT_FASTQC_THREADS" -o
  results/chip_seq/fastqc raw_data/${srr}_1.fastq.gz; else echo "FAIL: no FASTQ for $srr"; exit 1;
  fi' < raw_data/GSE32222_srr_ids.txt; shopt -s nullglob 2>/dev/null || true;
  files=(results/chip_seq/fastqc/*_fastqc.zip); [ ${#files[@]} -gt 0 ] || { echo 'FAIL: no FastQC
  reports produced'; exit 1; }
```

### 8. `bowtie2_align`

Align each run to GRCh38 with bowtie2 in parallel, auto-detecting PE/SE. Then fixmate, coordinate-sort, remove duplicates, apply a MAPQ≥10 filter, index the BAMs, and write flagstat reports. Bowtie2 stderr is tee'd to a log for MultiQC and also passed to the executor.


**Depends on:** build_bowtie2_index, download_fastq_files


```bash
set -euo pipefail; mkdir -p results/chip_seq/bowtie2_align; [ -s raw_data/GSE32222_srr_ids.txt ] ||
  { echo 'FAIL: missing srr list'; exit 1; }; ls results/chip_seq/bowtie2_index/genome.1.bt2* >
  /dev/null || { echo 'FAIL: missing bowtie2 index'; exit 1; }; export
  FLOWAGENT_BOWTIE2_THREADS="${FLOWAGENT_BOWTIE2_THREADS:-2}";
  PARALLEL="${FLOWAGENT_PARALLEL_SAMPLES:-4}"; xargs -P "$PARALLEL" -I {} bash -c 'set -eo pipefail;
  srr={}; out=results/chip_seq/bowtie2_align; idx=results/chip_seq/bowtie2_index/genome;
  T="$FLOWAGENT_BOWTIE2_THREADS"; if [ -s $out/${srr}.sorted.bam.bai ]; then echo "skip $srr
  (done)"; exit 0; fi; if [ -f raw_data/${srr}_1.fastq.gz ] && [ -f raw_data/${srr}_2.fastq.gz ];
  then reads="-1 raw_data/${srr}_1.fastq.gz -2 raw_data/${srr}_2.fastq.gz"; elif [ -f
  raw_data/${srr}.fastq.gz ]; then reads="-U raw_data/${srr}.fastq.gz"; elif [ -f
  raw_data/${srr}_1.fastq.gz ]; then reads="-U raw_data/${srr}_1.fastq.gz"; else echo "FAIL: no
  FASTQ for $srr"; exit 1; fi; bowtie2 -p "$T" --very-sensitive -x $idx $reads 2> >(tee
  $out/${srr}.bowtie2.log >&2) | samtools fixmate -m - - | samtools sort -@ "$T" -T $out/${srr}.tmp
  -o $out/${srr}.fixmate.bam -; samtools markdup -r $out/${srr}.fixmate.bam $out/${srr}.markdup.bam;
  samtools view -b -q 10 -F 4 -o $out/${srr}.sorted.bam $out/${srr}.markdup.bam; samtools index
  $out/${srr}.sorted.bam; samtools flagstat $out/${srr}.sorted.bam > $out/${srr}.flagstat.txt; rm -f
  $out/${srr}.fixmate.bam $out/${srr}.markdup.bam' < raw_data/GSE32222_srr_ids.txt; shopt -s
  nullglob 2>/dev/null || true; files=(results/chip_seq/bowtie2_align/*.sorted.bam); [ ${#files[@]}
  -gt 0 ] || { echo 'FAIL: no aligned BAMs produced'; exit 1; }
```

### 9. `build_chip_input_design`

Classify runs as ER-α ChIP or input control from the SRA runinfo. Pair each ChIP with its matched input, or with the pooled inputs when no sample-level match exists, and write a design file for peak calling.


**Depends on:** bowtie2_align, extract_srr_ids


```bash
set -euo pipefail; mkdir -p results/chip_seq/design; [ -s raw_data/GSE32222_runinfo.csv ] || { echo
  'FAIL: missing runinfo CSV'; exit 1; }; [ -s raw_data/GSE32222_srr_ids.txt ] || { echo 'FAIL:
  missing srr list'; exit 1; }; python3 - <<'EOF' import csv, os, sys srrs = [l.strip() for l in
  open('raw_data/GSE32222_srr_ids.txt') if l.strip()] rows = {} with
  open('raw_data/GSE32222_runinfo.csv', newline='') as f:     for r in csv.DictReader(f):         if
  r.get('Run'):             rows[r['Run']] = r def is_input(r):     txt = ' '.join(str(v) for v in
  r.values()).lower()     return ('input' in txt) or (' igg' in txt) bam = lambda s:
  'results/chip_seq/bowtie2_align/%s.sorted.bam' % s missing = [s for s in srrs if not
  os.path.exists(bam(s))] if missing:     sys.exit('FAIL: missing BAMs for ' + ','.join(missing))
  inputs = [s for s in srrs if s in rows and is_input(rows[s])] chips = [s for s in srrs if s not in
  inputs] if not chips:     sys.exit('FAIL: no ChIP runs identified') def key(s):     r =
  rows.get(s, {})     return r.get('BioSample') or r.get('SampleName') or r.get('Sample') or '' with
  open('results/chip_seq/design/design.txt', 'w') as out:     for c in chips:         matched = [i
  for i in inputs if key(i) and key(i) == key(c)]         ctrl = matched if matched else inputs
  out.write('%s:%s\n' % (c, ','.join(ctrl))) print('ChIP runs: %d, input runs: %d' % (len(chips),
  len(inputs))) if not inputs:     print('WARNING: no input controls detected in runinfo; MACS3 will
  run without control') EOF [ -s results/chip_seq/design/design.txt ] || { echo 'FAIL: empty design
  file'; exit 1; }; cat results/chip_seq/design/design.txt
```

### 10. `macs3_callpeak`

Call narrow peaks for each ER-α ChIP run against its matched input control(s) with MACS3, the maintained successor of MACS2 with the same CLI. Runs are processed in parallel, and a high-confidence peak set with -log10(q) > 5 is also written.


**Depends on:** build_chip_input_design


```bash
set -euo pipefail; mkdir -p results/chip_seq/peaks; [ -s results/chip_seq/design/design.txt ] || {
  echo 'FAIL: missing design file'; exit 1; }; PARALLEL="${FLOWAGENT_PARALLEL_SAMPLES:-4}"; xargs -P
  "$PARALLEL" -I {} bash -c 'set -eo pipefail; line={}; chip=${line%%:*}; ctrls=${line#*:};
  out=results/chip_seq/peaks; aln=results/chip_seq/bowtie2_align; [ -s $aln/${chip}.sorted.bam ] ||
  { echo "FAIL: missing BAM for $chip"; exit 1; }; ctrl_args=""; if [ -n "$ctrls" ]; then
  ctrl_args="-c"; for c in ${ctrls//,/ }; do [ -s $aln/${c}.sorted.bam ] || { echo "FAIL: missing
  control BAM $c"; exit 1; }; ctrl_args="$ctrl_args $aln/${c}.sorted.bam"; done; fi; macs3 callpeak
  -t $aln/${chip}.sorted.bam $ctrl_args -f BAM -g hs -q 0.01 -n ${chip} --outdir $out; [ -f
  $out/${chip}_peaks.narrowPeak ] || { echo "FAIL: no narrowPeak for $chip"; exit 1; }; awk -v
  OFS="\t" "\$9 > 5" $out/${chip}_peaks.narrowPeak > $out/${chip}_peaks.q5.narrowPeak' <
  results/chip_seq/design/design.txt; shopt -s nullglob 2>/dev/null || true;
  files=(results/chip_seq/peaks/*_peaks.narrowPeak); [ ${#files[@]} -gt 0 ] || { echo 'FAIL: no
  narrowPeak files produced'; exit 1; }
```

### 11. `multiqc`

Aggregate the FastQC reports, bowtie2 alignment logs, samtools flagstat reports and MACS3 peak summaries into a single MultiQC report.


**Depends on:** fastqc, bowtie2_align, macs3_callpeak


```bash
set -euo pipefail; mkdir -p results/chip_seq/qc; [ -d results/chip_seq/fastqc ] || { echo 'FAIL:
  missing fastqc dir'; exit 1; }; [ -d results/chip_seq/bowtie2_align ] || { echo 'FAIL: missing
  alignment dir'; exit 1; }; [ -d results/chip_seq/peaks ] || { echo 'FAIL: missing peaks dir'; exit
  1; }; multiqc -f results/chip_seq/fastqc results/chip_seq/bowtie2_align results/chip_seq/peaks -o
  results/chip_seq/qc; [ -s results/chip_seq/qc/multiqc_report.html ] || { echo 'FAIL: MultiQC
  report not produced'; exit 1; }
```
