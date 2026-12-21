"""LLM interface for workflow generation and command creation."""

import asyncio
import glob
import json
import logging
import os
import platform
import re
import shlex
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from openai import AsyncOpenAI

from ..config.settings import Settings
from ..utils.logging import get_logger
from .providers import create_provider, LLMProvider
from .schemas import (
    FilePatternResponse,
    PipelineContext,
    StepKind,
    WorkflowPlanSchema,
    WorkflowPlanSchemaNoDAG,
    to_json_schema,
)

# Initialize settings
settings = Settings()

logger = get_logger(__name__)


class LLMInterface:
    """Interface for LLM-based workflow generation.

    Now delegates API calls to the provider abstraction layer so that
    OpenAI, Anthropic, Google Gemini, and Ollama all work identically.
    """

    def __init__(self):
        """Initialize LLM interface."""
        self.logger = get_logger(__name__)

        # Check for .env file (warn, don't hard-fail -- keys may come from env)
        env_found = False
        current_env_path = Path(".env")
        if current_env_path.exists():
            env_found = True
        if not env_found and "USER_EXECUTION_DIR" in os.environ:
            user_dir_env_path = Path(os.environ["USER_EXECUTION_DIR"]) / ".env"
            if user_dir_env_path.exists():
                from dotenv import load_dotenv
                load_dotenv(dotenv_path=user_dir_env_path)
                env_found = True
                self.logger.info(f"Loaded .env file from USER_EXECUTION_DIR: {user_dir_env_path}")

        if not env_found:
            self.logger.warning(
                "No .env file found. Ensure LLM API keys are set via environment variables."
            )

        # Read the configuration NOW, not when this module was imported. The
        # module-level ``settings`` object is built once at import, so a
        # process that changes LLM_PROVIDER / LLM_MODEL afterwards (every
        # multi-model benchmark sweep does) would otherwise keep talking to
        # whichever model was configured first, under the new model's label.
        global settings
        cfg = settings = Settings()
        self.settings = cfg

        # Build the provider using new multi-provider settings
        api_key = cfg.active_api_key or cfg.OPENAI_API_KEY
        if not api_key:
            self.logger.error(
                "\n⚠️  No API key found for provider '%s'."
                "\n   Set the appropriate key in .env or environment variables."
                "\n   OPENAI_API_KEY, ANTHROPIC_API_KEY, or GOOGLE_API_KEY"
                "\n   (Bedrock uses the AWS credential chain + AWS_REGION)",
                cfg.LLM_PROVIDER,
            )
            raise ValueError(f"Missing API key for LLM provider '{cfg.LLM_PROVIDER}'")

        # Create multi-provider LLM backend
        provider_kwargs = {}
        if cfg.LLM_PROVIDER.lower() == "bedrock":
            if cfg.AWS_REGION:
                provider_kwargs["region"] = cfg.AWS_REGION
            if cfg.AWS_PROFILE:
                provider_kwargs["profile"] = cfg.AWS_PROFILE
        self.provider: LLMProvider = create_provider(
            cfg.LLM_PROVIDER,
            model=cfg.LLM_MODEL,
            api_key=api_key,
            base_url=cfg.LLM_BASE_URL or (
                cfg.OPENAI_BASE_URL if cfg.LLM_PROVIDER == "openai" else None
            ),
            **provider_kwargs,
        )

        # Keep a raw OpenAI client for backwards-compat paths that use it directly
        self.client = AsyncOpenAI(
            api_key=cfg.OPENAI_API_KEY or "unused",
            base_url=cfg.OPENAI_BASE_URL,
        )

    async def aclose(self) -> None:
        """Release httpx pools backing the provider and legacy client."""
        from .providers.provider_cleanup import aclose_client, aclose_provider
        await aclose_provider(self.provider)
        await aclose_client(self.client)

    WORKFLOW_TYPES = {
        "rna_seq_kallisto": {
            "keywords": [
                "rna-seq",
                "rnaseq",
                "kallisto",
                "pseudoalignment",
                "transcript",
                "expression",
            ],
            "tools": ["fastqc", "kallisto", "tximport", "deseq2", "multiqc"],
            "dir_structure": [
                "results/rna_seq_kallisto/fastqc",
                "results/rna_seq_kallisto/kallisto_index",
                "results/rna_seq_kallisto/kallisto_quant",
                "results/rna_seq_kallisto/deseq2",
                "results/rna_seq_kallisto/qc",
            ],
            "rules": [
                "FastQC: fastqc file.fastq.gz -o results/rna_seq_kallisto/fastqc",
                "Kallisto index: kallisto index -i results/rna_seq_kallisto/kallisto_index/transcripts.idx reference.fa",
                "Kallisto quant paired: kallisto quant -i results/rna_seq_kallisto/kallisto_index/transcripts.idx -o results/rna_seq_kallisto/kallisto_quant/sample_name read1.fastq.gz read2.fastq.gz",
                "Kallisto quant single: kallisto quant -i results/rna_seq_kallisto/kallisto_index/transcripts.idx -o results/rna_seq_kallisto/kallisto_quant/sample_name --single -l 200 -s 20 read.fastq.gz",
                "tximport: Rscript -e 'library(tximport); library(rtracklayer); gtf <- rtracklayer::import(\"raw_data/reference/annotation.gtf\"); tx <- gtf[gtf$type == \"transcript\"]; tx2gene <- unique(data.frame(TXNAME=tx$transcript_id, GENEID=tx$gene_id)); tx2gene$TXNAME <- sub(\"[.].*$\", \"\", tx2gene$TXNAME); quant_dir <- \"results/rna_seq_kallisto/kallisto_quant\"; samples <- list.dirs(quant_dir, recursive=FALSE, full.names=FALSE); files <- setNames(file.path(quant_dir, samples, \"abundance.h5\"), samples); txi <- tximport(files, type=\"kallisto\", tx2gene=tx2gene, ignoreTxVersion=TRUE, ignoreAfterBar=TRUE); saveRDS(txi, \"results/rna_seq_kallisto/deseq2/txi.rds\")'",
                "DESeq2: Rscript -e 'library(DESeq2); txi <- readRDS(\"results/rna_seq_kallisto/deseq2/txi.rds\"); coldata <- read.table(\"sample_conditions.tsv\", header=TRUE, row.names=1, sep=\"\\t\"); coldata$condition <- factor(coldata$condition); dds <- DESeqDataSetFromTximport(txi, colData=coldata[colnames(txi$counts),,drop=FALSE], design=~condition); dds <- DESeq(dds); write.csv(as.data.frame(results(dds)), \"results/rna_seq_kallisto/deseq2/deseq2_results.csv\")'",
                "MultiQC: multiqc results/rna_seq_kallisto/fastqc results/rna_seq_kallisto/kallisto_quant -o results/rna_seq_kallisto/qc",
            ],
        },
        "rna_seq_star": {
            "keywords": [
                "rna-seq",
                "rnaseq",
                "star",
                "featurecounts",
                "deseq2",
                "differential expression",
            ],
            "tools": ["fastqc", "star", "samtools", "featureCounts", "deseq2", "multiqc"],
            "dir_structure": [
                "results/rna_seq_star/fastqc",
                "results/rna_seq_star/star_index",
                "results/rna_seq_star/star_align",
                "results/rna_seq_star/counts",
                "results/rna_seq_star/deseq2",
                "results/rna_seq_star/qc",
            ],
            "rules": [
                "FastQC: fastqc file.fastq.gz -o results/rna_seq_star/fastqc",
                "STAR index: STAR --runMode genomeGenerate --genomeDir results/rna_seq_star/star_index --genomeFastaFiles reference.fa --sjdbGTFfile annotation.gtf --runThreadN 8",
                "STAR align paired: STAR --runMode alignReads --genomeDir results/rna_seq_star/star_index --readFilesIn read1.fastq.gz read2.fastq.gz --readFilesCommand zcat --outSAMtype BAM SortedByCoordinate --outFileNamePrefix results/rna_seq_star/star_align/sample_ --runThreadN 8",
                "featureCounts: featureCounts -a annotation.gtf -o results/rna_seq_star/counts/counts.txt -p --countReadPairs -T 8 results/rna_seq_star/star_align/*Aligned.sortedByCoord.out.bam",
                "DESeq2: Rscript -e 'library(DESeq2); cts <- read.table(\"results/rna_seq_star/counts/counts.txt\", header=TRUE, row.names=1, sep=\"\\t\", comment.char=\"#\"); coldata <- read.table(\"sample_conditions.tsv\", header=TRUE, row.names=1); dds <- DESeqDataSetFromMatrix(countData=cts[,rownames(coldata)], colData=coldata, design=~condition); dds <- DESeq(dds); write.csv(as.data.frame(results(dds)), \"results/rna_seq_star/deseq2/deseq2_results.csv\")'",
                "MultiQC: multiqc results/rna_seq_star/fastqc results/rna_seq_star/star_align results/rna_seq_star/counts -o results/rna_seq_star/qc",
            ],
        },
        "rna_seq_hisat": {
            "keywords": [
                "rna-seq",
                "rnaseq",
                "hisat",
                "hisat2",
                "mapping",
                "spliced alignment",
            ],
            "tools": ["fastqc", "hisat2", "samtools", "featureCounts", "multiqc"],
            "dir_structure": [
                "results/rna_seq_hisat/fastqc",
                "results/rna_seq_hisat/hisat2_index",
                "results/rna_seq_hisat/hisat2_align",
                "results/rna_seq_hisat/counts",
                "results/rna_seq_hisat/qc",
            ],
            "rules": [
                "FastQC: fastqc file.fastq.gz -o results/rna_seq_hisat/fastqc",
                "HISAT2 index: hisat2-build reference.fa results/rna_seq_hisat/hisat2_index/genome",
                "HISAT2 align: hisat2 -x results/rna_seq_hisat/hisat2_index/genome -U file.fastq.gz -S results/rna_seq_hisat/hisat2_align/sample.sam",
                "SAM to BAM: samtools view -bS results/rna_seq_hisat/hisat2_align/sample.sam > results/rna_seq_hisat/hisat2_align/sample.bam",
                "Sort BAM: samtools sort results/rna_seq_hisat/hisat2_align/sample.bam -o results/rna_seq_hisat/hisat2_align/sample.sorted.bam",
                "Index BAM: samtools index results/rna_seq_hisat/hisat2_align/sample.sorted.bam",
                "FeatureCounts: featureCounts -a annotation.gtf -o results/rna_seq_hisat/counts/counts.txt results/rna_seq_hisat/hisat2_align/sample.sorted.bam",
                "MultiQC: multiqc results/rna_seq_hisat/fastqc results/rna_seq_hisat/hisat2_align results/rna_seq_hisat/counts -o results/rna_seq_hisat/qc",
            ],
        },
        "chip_seq": {
            "keywords": ["chip-seq", "chipseq", "chip", "peaks", "binding sites"],
            # MACS3 is the maintained successor of macs2 (same CLI, same
            # narrowPeak output). The bioconda macs2 wheel was compiled
            # against an older glibc and crashes on glibc≥2.31 with
            # ``undefined symbol: __log_finite``. macs3 has no such
            # issue. Prefer macs3 throughout.
            "tools": ["fastqc", "bowtie2", "samtools", "macs3", "multiqc"],
            "dir_structure": [
                "results/chip_seq/fastqc",
                "results/chip_seq/bowtie2_index",
                "results/chip_seq/bowtie2_align",
                "results/chip_seq/peaks",
                "results/chip_seq/qc",
            ],
            "rules": [
                "FastQC: fastqc file.fastq.gz -o results/chip_seq/fastqc",
                "Bowtie2 index: bowtie2-build reference.fa results/chip_seq/bowtie2_index/genome",
                "Bowtie2 align: bowtie2 -x results/chip_seq/bowtie2_index/genome -U file.fastq.gz -S results/chip_seq/bowtie2_align/sample.sam",
                "SAM to BAM: samtools view -bS results/chip_seq/bowtie2_align/sample.sam > results/chip_seq/bowtie2_align/sample.bam",
                "Sort BAM: samtools sort results/chip_seq/bowtie2_align/sample.bam -o results/chip_seq/bowtie2_align/sample.sorted.bam",
                "Index BAM: samtools index results/chip_seq/bowtie2_align/sample.sorted.bam",
                "MACS3 peaks: macs3 callpeak -t results/chip_seq/bowtie2_align/sample.sorted.bam -c results/chip_seq/bowtie2_align/control.sorted.bam -f BAM -g hs -n sample --outdir results/chip_seq/peaks",
                "MultiQC: multiqc results/chip_seq/fastqc results/chip_seq/bowtie2_align -o results/chip_seq/qc",
            ],
        },
        "single_cell_10x": {
            "keywords": [
                "single-cell",
                "single cell",
                "scRNA-seq",
                "10x",
                "cellranger",
                "10x genomics",
            ],
            "tools": ["cellranger", "fastqc", "multiqc"],
            "dir_structure": [
                "results/single_cell_10x/fastqc",
                "results/single_cell_10x/cellranger",
                "results/single_cell_10x/qc",
            ],
            "rules": [
                "FastQC: fastqc file.fastq.gz -o results/single_cell_10x/fastqc",
                "CellRanger count: cellranger count --id=sample_name --fastqs=fastq_path --transcriptome=transcriptome_path --localcores=8 --localmem=64",
                "MultiQC: multiqc results/single_cell_10x/fastqc results/single_cell_10x/cellranger -o results/single_cell_10x/qc",
            ],
        },
        "single_cell_kb": {
            "keywords": [
                "single-cell",
                "single cell",
                "scRNA-seq",
                "single-nuclei",
                "single nuclei",
                "snRNA-seq",
                "kallisto",
                "bustools",
                "kb",
                "kb-python",
            ],
            "tools": ["kb-python", "fastqc", "multiqc"],
            "dir_structure": [
                "results/single_cell_kb/fastqc",
                "results/single_cell_kb/kb_count",
                "results/single_cell_kb/kb_ref",
                "results/single_cell_kb/qc",
            ],
            "rules": [
                "FastQC: fastqc file.fastq.gz -o results/single_cell_kb/fastqc",
                "KB ref (standard RNA-seq): kb ref -i results/single_cell_kb/kb_ref/index.idx -g results/single_cell_kb/kb_ref/t2g.txt -f1 results/single_cell_kb/kb_ref/cdna.fa --workflow standard {reference_fasta} {reference_gtf}",
                "KB ref (single-nuclei): kb ref -i results/single_cell_kb/kb_ref/index.idx -g results/single_cell_kb/kb_ref/t2g.txt -f1 results/single_cell_kb/kb_ref/cdna.fa -f2 results/single_cell_kb/kb_ref/unprocessed.fa -c1 results/single_cell_kb/kb_ref/cdna_t2c.txt -c2 results/single_cell_kb/kb_ref/unprocessed_t2c.txt --workflow nucleus {reference_fasta} {reference_gtf}",
                "KB count (standard RNA-seq): kb count -i results/single_cell_kb/kb_ref/index.idx -g results/single_cell_kb/kb_ref/t2g.txt -x 10xv3 -o results/single_cell_kb/kb_count/sample_name --workflow standard -t 8 {read1} {read2}",
                "KB count (single-nuclei): kb count -i results/single_cell_kb/kb_ref/index.idx -g results/single_cell_kb/kb_ref/t2g.txt -x 10xv3 -o results/single_cell_kb/kb_count/sample_name --workflow nucleus -t 8 {read1} {read2}",
                "MultiQC: multiqc results/single_cell_kb/fastqc results/single_cell_kb/kb_count -o results/single_cell_kb/qc",
            ],
        },
        "single_cell_salmon": {
            "keywords": [
                "single-cell",
                "single cell",
                "scRNA-seq",
                "salmon",
                "alevin",
                "alevin-fry",
            ],
            "tools": ["salmon", "alevin-fry", "fastqc", "multiqc"],
            "dir_structure": [
                "results/single_cell_salmon/fastqc",
                "results/single_cell_salmon/salmon_index",
                "results/single_cell_salmon/alevin_map",
                "results/single_cell_salmon/alevin_quant",
                "results/single_cell_salmon/qc",
            ],
            "rules": [
                "FastQC: fastqc file.fastq.gz -o results/single_cell_salmon/fastqc",
                "Salmon index: salmon index -t transcripts.fa -i results/single_cell_salmon/salmon_index/transcriptome -p 8",
                "Salmon alevin: salmon alevin -l ISR -i results/single_cell_salmon/salmon_index/transcriptome --chromium -1 read_1.fastq.gz -2 read_2.fastq.gz -p 8 -o results/single_cell_salmon/alevin_map/sample_name --tgMap transcript_to_gene.txt",
                "Alevin-fry generate permit: alevin-fry generate-permit-list -d fw -k -i results/single_cell_salmon/alevin_map/sample_name",
                "Alevin-fry collate: alevin-fry collate -t 8 -i results/single_cell_salmon/alevin_map/sample_name",
                "Alevin-fry quant: alevin-fry quant -t 8 -i results/single_cell_salmon/alevin_map/sample_name -o results/single_cell_salmon/alevin_quant/sample_name --resolution cr-like --use-mtx",
                "MultiQC: multiqc results/single_cell_salmon/fastqc results/single_cell_salmon/alevin_map results/single_cell_salmon/alevin_quant -o results/single_cell_salmon/qc",
            ],
        },
        "hic": {
            "keywords": [
                "hi-c",
                "hic",
                "hi c",
                "chromosome conformation",
                "3d genome",
                "chromatin interaction",
                "nuclear organization",
                "contact map",
            ],
            "tools": [
                "fastqc",
                "multiqc",
                "bowtie2",
                "samtools",
                "cooler",
                "pairix",
                "hicexplorer",
                "juicer",
            ],
            "dir_structure": [
                "results/hic/fastqc",
                "results/hic/mapped",
                "results/hic/pairs",
                "results/hic/matrices",
                "results/hic/mcool",
                "results/hic/tads",
                "results/hic/plots",
                "results/hic/qc",
            ],
            "rules": [
                "FastQC: {read1} {read2} -o results/hic/fastqc",
                "Bowtie2 (read1): bowtie2 -x {reference_index} -U {read1} --very-sensitive -p 8 | samtools view -Shb - > results/hic/mapped/read1.bam",
                "Bowtie2 (read2): bowtie2 -x {reference_index} -U {read2} --very-sensitive -p 8 | samtools view -Shb - > results/hic/mapped/read2.bam",
                "Sort BAMs: samtools sort -@ 8 results/hic/mapped/read1.bam -o results/hic/mapped/read1.sorted.bam && samtools sort -@ 8 results/hic/mapped/read2.bam -o results/hic/mapped/read2.sorted.bam",
                "Index BAMs: samtools index results/hic/mapped/read1.sorted.bam && samtools index results/hic/mapped/read2.sorted.bam",
                "Merge Pairs: pairtools parse --min-mapq 40 --walks-policy 5unique --max-inter-align-gap 30 --nproc-in 8 --nproc-out 8 --chroms-path {chrom_sizes} results/hic/mapped/read1.sorted.bam results/hic/mapped/read2.sorted.bam > results/hic/pairs/merged.pairs",
                "Sort Pairs: pairtools sort --nproc 8 results/hic/pairs/merged.pairs > results/hic/pairs/merged.sorted.pairs",
                "Deduplicate: pairtools dedup --nproc-in 8 --nproc-out 8 --mark-dups --output results/hic/pairs/merged.sorted.dedup.pairs results/hic/pairs/merged.sorted.pairs",
                "Convert to Cool: cooler cload pairs -c1 2 -p1 3 -c2 4 -p2 5 {chrom_sizes}:1000 results/hic/pairs/merged.sorted.dedup.pairs results/hic/matrices/contact_matrix.cool",
                "Balance Matrix: cooler balance -p 8 results/hic/matrices/contact_matrix.cool",
                "Create Multi-res: cooler zoomify --balance -p 8 results/hic/matrices/contact_matrix.cool -o results/hic/mcool/contact_matrix.mcool",
                "Call TADs: hicFindTADs -m results/hic/matrices/contact_matrix.cool --outPrefix results/hic/tads/domains --correctForMultipleTesting fdr",
                "Plot Contact Map: hicPlotMatrix -m results/hic/matrices/contact_matrix.cool -o results/hic/plots/contact_map.pdf --log1p --dpi 300",
                "MultiQC: multiqc results/hic/fastqc results/hic/mapped results/hic/pairs -o results/hic/qc",
            ],
        },
    }

    analysis_prompt = {
        "rna_seq_kallisto": {
            "description": "RNA-seq workflow using Kallisto for transcript quantification",
            "input_patterns": ["*.fastq.gz", "*.fq.gz"],
            "output_dirs": [
                "results/rna_seq_kallisto/fastqc",
                "results/rna_seq_kallisto/kallisto_index",
                "results/rna_seq_kallisto/kallisto_quant",
                "results/rna_seq_kallisto/qc",
            ],
            "rules": [
                "FastQC: Use exact input filenames for FastQC analysis",
                "Kallisto index: Use exact reference filename for index creation",
                "Kallisto quant paired: Use exact sample name from input files for output directory",
                "Kallisto quant single: Use exact sample name from input files for output directory",
                "MultiQC: Analyze all QC and quantification results",
            ],
            "workflow_prompt": """Generate a Kallisto RNA-seq workflow using:
Input files: {input_files}
Reference: {reference}
Sample name: {sample_name}

The workflow should:
1. Create output directories
2. Run FastQC on input files
3. Create Kallisto index
4. Run Kallisto quantification
5. Generate MultiQC report

Use the exact sample name '{sample_name}' for output directories.""",
            "sample_suffixes": [".fastq.1.gz", ".fastq.2.gz", ".fq.1.gz", ".fq.2.gz"],
        },
    }

    WORKFLOW_CONFIG = {
        "resources": {
            "minimal": {
                "cpus": 1,
                "memory_mb": 2000,
                "time_min": 30,
                "description": "For lightweight tasks like FastQC, MultiQC, and basic file operations",
            },
            "default": {
                "cpus": 1,
                "memory_mb": 4000,
                "time_min": 60,
                "description": "Standard profile for most preprocessing tasks",
            },
            "high_memory": {
                "cpus": 1,
                "memory_mb": 32000,
                "time_min": 120,
                "description": "For memory-intensive tasks like genome indexing",
            },
            "multi_thread": {
                "cpus": 8,
                "memory_mb": 16000,
                "time_min": 120,
                "description": "For CPU-intensive tasks that can be parallelized",
            },
            "high_memory_parallel": {
                "cpus": 8,
                "memory_mb": 64000,
                "time_min": 240,
                "description": "For memory and CPU-intensive tasks like large BAM processing",
            },
        },
        "task_resources": {
            # Quality Control
            "fastqc": {
                "profile": "minimal",
                "reason": "FastQC is a lightweight QC tool",
            },
            "multiqc": {
                "profile": "minimal",
                "reason": "MultiQC aggregates reports with minimal resources",
            },
            # RNA-seq Tasks
            "kallisto_index": {
                "profile": "high_memory",
                "reason": "Indexing requires significant memory",
            },
            "kallisto_quant": {
                "profile": "multi_thread",
                "reason": "Quantification benefits from parallelization",
            },
            "hisat2_index": {
                "profile": "high_memory",
                "reason": "Genome indexing",
            },
            "hisat2_align": {
                "profile": "multi_thread",
                "reason": "Alignment benefits from parallelization",
            },
            "featureCounts": {
                "profile": "high_memory",
                "reason": "Counting needs good memory",
            },
            # ChIP-seq Tasks
            "bowtie2_index": {
                "profile": "high_memory",
            },
            "bowtie2_align": {
                "profile": "multi_thread",
            },
            "macs3_callpeak": {
                "profile": "high_memory",
                "reason": "Peak calling can be memory intensive",
            },
            "macs2_callpeak": {
                "profile": "high_memory",
                "reason": "Peak calling can be memory intensive (prefer macs3 — bioconda macs2 has glibc symbol issues)",
            },
            # BAM Processing
            "samtools_sort": {
                "profile": "high_memory_parallel",
                "reason": "Sorting large BAMs needs memory and CPU",
            },
            "samtools_index": {
                "profile": "default",
            },
            "samtools_view": {
                "profile": "multi_thread",
            },
            # Single-cell Tasks
            "cellranger_count": {
                "profile": "high_memory_parallel",
                "reason": "Cell Ranger needs lots of resources",
            },
            "alevin_fry": {
                "profile": "high_memory_parallel",
            },
            "kb_count": {
                "profile": "multi_thread",
            },
        },
        "scaling_factors": {
            # File size based scaling
            "size_tiers": [
                {"threshold_gb": 5, "memory_multiplier": 1.0, "time_multiplier": 1.0},
                {"threshold_gb": 10, "memory_multiplier": 1.2, "time_multiplier": 1.3},
                {"threshold_gb": 20, "memory_multiplier": 1.5, "time_multiplier": 1.5},
                {"threshold_gb": 50, "memory_multiplier": 2.0, "time_multiplier": 2.0},
                {"threshold_gb": 100, "memory_multiplier": 3.0, "time_multiplier": 2.5},
            ],
            # Tool type scaling characteristics
            "tool_characteristics": {
                "memory_intensive": {
                    "patterns": ["index", "build", "merge", "sort", "assembly", "peak"],
                    "memory_weight": 1.5,
                    "time_weight": 1.2,
                },
                "cpu_intensive": {
                    "patterns": ["align", "map", "quant", "call", "analyze"],
                    "memory_weight": 1.2,
                    "time_weight": 1.5,
                },
                "io_intensive": {
                    "patterns": ["compress", "decompress", "convert", "dump"],
                    "memory_weight": 1.0,
                    "time_weight": 1.3,
                },
            },
        },
    }

    GEO_DOWNLOAD_STEPS = {
        'check_entrez_tools': {
            'command': 'command -v esearch && command -v efetch',
            'description': 'Verify Entrez Direct tools are available'
        },
    }

    # Primary analysis tools whose explicit mention in a prompt signals that
    # the user wants that specific tool, not a generic keyword-matched workflow.
    # Generic/supporting tools (fastqc, multiqc, samtools, picard, etc.) are
    # excluded because they appear across many workflow types.
    # Genomes we know how to fetch from Ensembl. When a prompt names one of
    # these keys, the STAR workflow inserts a ``download_reference`` step
    # that pulls the matching primary-assembly FASTA and GTF from Ensembl
    # so the user does not have to stage reference files manually.
    _GENOME_REFERENCES = {
        # prompt keyword (lowercase): (species, assembly, ensembl_release)
        # Mouse: GRCm39 is current; GRCm38 (mm10) was last in Ensembl
        # release-102 (Nov 2020) and is still widely cited.
        "grcm39": ("mus_musculus", "GRCm39", 112),
        "mm39":   ("mus_musculus", "GRCm39", 112),
        "grcm38": ("mus_musculus", "GRCm38", 102),
        "mm10":   ("mus_musculus", "GRCm38", 102),
        # Human: GRCh38 is current; GRCh37 (hg19) is still common in
        # clinical pipelines and was last in Ensembl release-75.
        "grch38": ("homo_sapiens", "GRCh38", 112),
        "hg38":   ("homo_sapiens", "GRCh38", 112),
        "grch37": ("homo_sapiens", "GRCh37", 75),
        "hg19":   ("homo_sapiens", "GRCh37", 75),
        "grcz11": ("danio_rerio", "GRCz11", 112),
        "wbcel235": ("caenorhabditis_elegans", "WBcel235", 112),
        "bdgp6":  ("drosophila_melanogaster", "BDGP6.46", 112),
        # Rat — GSE-style RNA-seq case studies sometimes use these
        "mratbn7":   ("rattus_norvegicus", "mRatBN7.2", 112),
        "rnor6":     ("rattus_norvegicus", "Rnor_6.0", 104),
    }

    _PRIMARY_TOOLS = {
        # Aligners / quantifiers / callers — the tools that define a workflow
        "kallisto", "salmon", "star", "starsolo", "hisat2", "bowtie2",
        "bwa", "minimap2", "bismark", "cellranger",
        "macs3", "macs2", "gatk", "haplotypecaller", "bcftools",
        "featurecounts", "htseq-count", "htseq", "stringtie", "cufflinks",
        "kraken2", "bracken", "metaphlan",
        "manta", "delly", "medaka", "clair3",
        "kb-python", "fastp",
    }

    # Universal support tools that show up in almost every bioinformatics
    # pipeline regardless of workflow type. Always appended to the workflow-
    # specific allowlist so per-workflow hint lists don't have to enumerate
    # every glue command.
    _UNIVERSAL_SUPPORT_TOOLS = (
        "samtools", "bedtools", "picard", "bcftools",
        "fastqc", "multiqc", "trim_galore", "cutadapt", "fastp",
        "wget", "curl", "tar", "gzip", "gunzip", "tabix", "bgzip",
    )

    # Mapping of search patterns to canonical names (handles "trim galore" vs
    # "trim_galore", "bwa-mem" vs "bwa", etc.)
    _TOOL_ALIASES = {
        "trim galore": "trim_galore",
        "trim_galore": "trim_galore",
        "bwa-mem": "bwa",
        "haplotypecaller": "gatk",
        "kb-python": "kb",
        "htseq": "htseq-count",
    }

    # Tool-equivalence groups: tools that share a CLI / output format and are
    # therefore interchangeable for workflow-type matching, even if a workflow
    # canonicalises on one specific name. Used by ``_detect_workflow_type``'s
    # tool-compatibility guard to avoid spurious fallbacks to ``custom`` when
    # a user prompt names a sibling tool.
    #
    # Keep canonical names in each workflow's ``tools`` list intact; this
    # mapping is consulted *only* by the guard. Add a new group when a real
    # benchmark prompt (or user report) demonstrates a misclassification.
    _TOOL_EQUIVALENCE = {
        # macs2 and macs3 share the same CLI and narrowPeak output. FlowAgent
        # prefers macs3 in plans because the bioconda macs2 wheel crashes on
        # glibc≥2.31 (see chip_seq workflow comment), but a prompt asking for
        # macs2 should still match chip_seq.
        "macs2": "macs",
        "macs3": "macs",
    }

    def _detect_mentioned_tools(self, prompt: str) -> Set[str]:
        """Extract primary bioinformatics tools explicitly named in *prompt*."""
        prompt_lower = prompt.lower()
        found: Set[str] = set()
        # Check aliases first (multi-word patterns)
        for pattern, canonical in self._TOOL_ALIASES.items():
            if pattern in prompt_lower:
                found.add(canonical)
        # Check single-word primary tools
        for tool in self._PRIMARY_TOOLS:
            if tool in prompt_lower:
                found.add(tool)
        return found

    # Tools that appear in many workflows and therefore say nothing about
    # which workflow the user wants.
    _GENERIC_TOOLS = frozenset({
        "fastqc", "multiqc", "samtools", "picard", "bedtools",
        "deeptools", "trim_galore",
    })

    def _template_is_binding(self, prompt: str, workflow_type: str) -> bool:
        """True when the matched template's tool recipe should be mandatory.

        A keyword match alone ("RNA-seq", "ChIP") identifies an assay
        family, not a toolchain: long-read, single-cell and small-RNA
        requests all contain "RNA-seq" yet need different tools. The
        recipe is therefore binding only when the prompt itself names a
        specific primary tool (``_detect_workflow_type`` has already
        checked that any named tool is compatible with the template).
        ``FLOWAGENT_TEMPLATE_MODE=strict`` restores the old always-binding
        behaviour.
        """
        from .tool_hint_flags import template_mode

        if workflow_type == "custom":
            return False
        if template_mode() == "strict":
            return True
        return bool(self._detect_mentioned_tools(prompt) - self._GENERIC_TOOLS)

    def _tool_hint_for_workflow_type(self, workflow_type: str) -> List[str]:
        """Return a workflow-type-restricted tool allowlist for the planner prompt.

        Drives the "valid tool list" hint injected into ``enhanced_prompt``
        (todo T3 in the FlowAgent architecture review). Restricting the hint
        per-workflow rather than dumping every Bioconda entry keeps the prompt
        small and focused: the LLM is told exactly which tools belong in this
        workflow, not the full 16k-entry catalog.

        For known workflow types: the workflow's own ``tools`` list +
        universal support tools (samtools, multiqc, wget, …).

        For ``custom`` (and unknown types): falls back to ``_PRIMARY_TOOLS``
        + universal support, so the hint is still meaningful but covers the
        broader space of valid bioinformatics tools.
        """
        wf_cfg = self.WORKFLOW_TYPES.get(workflow_type, {})
        wf_tools: List[str] = list(wf_cfg.get("tools") or [])
        if not wf_tools:
            wf_tools = sorted(self._PRIMARY_TOOLS)
        # Stable de-dup that preserves first-seen order so workflow-specific
        # tools appear before generic glue (helps the LLM pick the canonical
        # tool over an interchangeable support util).
        seen: Set[str] = set()
        ordered: List[str] = []
        for t in list(wf_tools) + list(self._UNIVERSAL_SUPPORT_TOOLS):
            tl = t.lower()
            if tl in seen:
                continue
            seen.add(tl)
            ordered.append(t)
        return ordered

    # Current Ensembl assembly for an organism, used only when the prompt
    # names no assembly but a public accession's own metadata states the
    # organism (a fact from the repository, not a guess).
    _ORGANISM_DEFAULT_ASSEMBLY = {
        "homo sapiens": "grch38",
        "mus musculus": "grcm39",
        "danio rerio": "grcz11",
        "caenorhabditis elegans": "wbcel235",
        "drosophila melanogaster": "bdgp6",
        "rattus norvegicus": "mratbn7",
    }

    def _reference_genome_for(
        self, prompt: str, organism: Optional[str] = None,
    ) -> Optional[Dict[str, str]]:
        """Genome named in *prompt*; failing that, the current assembly for
        *organism* (e.g. the organism GEO records for the accession)."""
        genome = self._detect_reference_genome(prompt)
        if genome or not organism:
            return genome
        for name in re.split(r"[;,]", organism.lower()):
            key = self._ORGANISM_DEFAULT_ASSEMBLY.get(name.strip())
            if key:
                self.logger.info(
                    "Prompt names no assembly; using %s for organism %r",
                    key, name.strip(),
                )
                return self._detect_reference_genome(key)
        return None

    def _detect_reference_genome(self, prompt: str) -> Optional[Dict[str, str]]:
        """Return Ensembl URLs for a reference genome named in *prompt*.

        Looks for a case-insensitive whole-word match against
        ``_GENOME_REFERENCES``. Returns ``None`` if no known genome is
        mentioned — callers should then fall back to placeholder paths so
        the user can supply their own reference.

        URL liveness is **not** validated here — call
        :meth:`_validate_genome_urls` after this if you want a HEAD-checked
        result (todo T5). Keeping construction sync + validation async
        means tests and offline callers don't need a network roundtrip.
        """
        p = prompt.lower()
        for key, (species, assembly, release) in self._GENOME_REFERENCES.items():
            if re.search(rf"\b{re.escape(key)}\b", p):
                species_filename = species[0].upper() + species[1:]
                base = f"https://ftp.ensembl.org/pub/release-{release}"
                return {
                    "assembly": assembly,
                    "fasta_url": (
                        f"{base}/fasta/{species}/dna/"
                        f"{species_filename}.{assembly}.dna.primary_assembly.fa.gz"
                    ),
                    "cdna_url": (
                        f"{base}/fasta/{species}/cdna/"
                        f"{species_filename}.{assembly}.cdna.all.fa.gz"
                    ),
                    "gtf_url": (
                        f"{base}/gtf/{species}/"
                        f"{species_filename}.{assembly}.{release}.gtf.gz"
                    ),
                }
        return None

    # ── Download URLs that do not exist ─────────────────────────────────
    _PLAN_URL_RE = re.compile(r"https?://[^\s'\"<>|;)\\]+")

    # Statuses that mean the file cannot be downloaded: missing (404, 410) or refused
    # (401, 403; object stores answer 403 for a key that does not exist). The status
    # is taken after a GET fallback, so a server that merely refuses HEAD is not caught.
    _UNAVAILABLE = (401, 403, 404, 410)

    @classmethod
    def _static_urls(cls, command: str) -> List[str]:
        """HTTP(S) URLs written literally in a command (not built from variables)."""
        out = []
        for u in cls._PLAN_URL_RE.findall(command or ""):
            u = u.rstrip(".,")
            if not any(c in u for c in "${}`*[]") and u not in out:
                out.append(u)
        return out

    async def _dead_urls(self, steps: List[Dict[str, Any]]) -> Dict[str, List[str]]:
        """Map each URL the server reports as missing or refused to the steps using it.

        A URL that cannot be reached at all is not reported: only a definite
        "does not exist" is acted on.
        """
        from .live_catalog import url_status
        by_url: Dict[str, List[str]] = {}
        for step in steps or []:
            for u in self._static_urls(step.get("command", "")):
                by_url.setdefault(u, []).append(step.get("name", "?"))
        if not by_url:
            return {}
        statuses = await asyncio.gather(*[url_status(u) for u in by_url])
        return {u: names for (u, names), st in zip(by_url.items(), statuses) if st in self._UNAVAILABLE}

    async def repair_dead_urls(
        self, steps: List[Dict[str, Any]], *, max_rounds: int = 2,
    ) -> List[Dict[str, Any]]:
        """Check every download URL in a plan before it runs and repair missing ones.

        A plan can contain a download address that looks plausible but does
        not exist on the server. Without this check the download fails
        part-way through a run, and the recovery loop, which has no way to
        know the right address, gives up. Here each literal URL is checked
        first; for those the server reports as unavailable the model is
        shown the failure together with the addresses this package has
        verified, and asked to rewrite the affected steps.

        Returns the (possibly repaired) steps. URLs that are still missing
        after ``max_rounds`` are logged as errors and listed on the first
        step under ``dead_urls`` so the caller can stop before executing.
        Does nothing when the live catalog is disabled.
        """
        from .reference_registry import PREBUILT_BOWTIE2_INDEXES, VERIFIED_REFERENCE_URLS
        dead = await self._dead_urls(steps)
        for round_no in range(1, max_rounds + 1):
            if not dead:
                break
            self.logger.warning(
                "Plan contains %d download URL(s) that do not exist: %s — asking the model to repair (round %d)",
                len(dead), "; ".join(dead), round_no)
            verified = "\n".join(f"  {k}: {v}" for k, v in PREBUILT_BOWTIE2_INDEXES.items())
            system = (
                "You repair download steps in a bioinformatics workflow plan. Some URLs in the plan do not exist "
                "(the server returns HTTP 404 or 403). Do not guess another file name on the same host. Use an address "
                "from the verified lists below. For a reference genome, take the verified FASTA and, if an aligner "
                "index is needed and no verified prebuilt one fits, build it with the aligner's own build command. "
                "If a command tries several URLs in turn, replace all of them with one verified address. If the "
                "name or location of a downloaded file changes, update the rest of that command and every later "
                "step that refers to it, including decompression (.gz, .zip) and the contig naming it implies "
                "(UCSC and the NCBI analysis set use chr20; Ensembl uses 20). Return JSON only: {\"steps\": [...]} containing every step you changed, each with "
                "the same name and the same keys as before. Do not rename, add or remove steps."
            )
            user = (
                "URLs that cannot be downloaded (HTTP 404 or 403):\n" + "\n".join(f"  {u} (used by: {', '.join(n)})" for u, n in dead.items())
                + "\n\nVerified prebuilt Bowtie2 indexes (zip archives; each unpacks to <stem>.1.bt2 etc. with no "
                "wrapper directory, so pass <directory>/<stem> to bowtie2 -x):\n" + verified
                + "\n\nVerified reference genomes and benchmark files:\n"
                + "\n".join(f"  {k}: {v}" for k, v in VERIFIED_REFERENCE_URLS.items())
                + "\n\nCurrent plan steps:\n" + json.dumps(
                    [{k: s.get(k) for k in ("name", "command", "dependencies", "outputs", "description") if k in s} for s in steps], indent=1)
            )
            try:
                reply = await self._call_openai([{"role": "system", "content": system}, {"role": "user", "content": user}])
                fixed = json.loads(self._clean_llm_response(reply or "")).get("steps") or []
            except Exception as exc:
                self.logger.error("Could not repair missing download URLs: %s", exc)
                break
            by_name = {s.get("name"): s for s in steps}
            changed = 0
            for f in fixed:
                if isinstance(f, dict) and f.get("name") in by_name and f.get("command"):
                    by_name[f["name"]].update({k: v for k, v in f.items() if k in ("command", "outputs", "description", "dependencies")})
                    self._note_model_steps([f], revised=True)
                    changed += 1
            self.logger.info("URL repair round %d rewrote %d step(s)", round_no, changed)
            if not changed:
                break
            dead = await self._dead_urls(steps)
        if dead and steps:
            self.logger.error("Download URL(s) still missing after repair: %s", "; ".join(dead))
            steps[0]["dead_urls"] = sorted(dead)
        elif steps:
            steps[0].pop("dead_urls", None)
        return steps

    async def _validate_genome_urls(
        self, genome: Optional[Dict[str, str]],
    ) -> Optional[Dict[str, str]]:
        """HEAD-check the URLs returned by :meth:`_detect_reference_genome`.

        Returns the input dict unchanged if every URL is reachable, ``None``
        if any URL fails (so the caller falls back to placeholder paths
        rather than shipping a stale-URL plan that 404s downstream).
        Behaviour is unchanged when ``FLOWAGENT_LIVE_CATALOG=false`` —
        the validator returns the dict without checking.

        Closes the silent-stale-URL failure mode named in §B3 of the
        architecture review (todo T5). Pre-flight prevention rather than
        recovery-time correction; see :mod:`flowagent.core.live_catalog`.
        """
        if not genome:
            return None
        try:
            from .live_catalog import all_urls_alive, is_enabled
        except ImportError:
            return genome
        if not is_enabled():
            return genome
        urls_to_check = {
            k: v for k, v in genome.items()
            if k.endswith("_url") and isinstance(v, str)
        }
        if not urls_to_check:
            return genome
        try:
            results = await all_urls_alive(urls_to_check)
        except Exception as e:
            self.logger.debug("Genome URL validation crashed: %s", e)
            return genome
        dead = [k for k, ok in results.items() if not ok]
        if dead:
            self.logger.warning(
                "Reference genome URL(s) failed liveness check: %s "
                "(release/path may have moved on Ensembl). Falling back "
                "to placeholder paths so the planner doesn't ship stale "
                "URLs.",
                ", ".join(f"{k}={urls_to_check[k]}" for k in dead),
            )
            return None
        self.logger.debug(
            "All %d Ensembl URLs alive for %s",
            len(urls_to_check), genome.get("assembly", "?"),
        )
        return genome

    def _custom_workflow_config(self) -> Dict[str, Any]:
        """Return the template config used for custom (free-form) workflows."""
        return {
            "keywords": [],
            "tools": [],
            "dir_structure": [
                "results/workflow/raw_data",
                "results/workflow/processed_data",
                "results/workflow/qc",
                "results/workflow/analysis",
                "results/workflow/output",
            ],
            "rules": [
                "# This is a custom workflow. Consider the following guidelines:",
                "1. Choose appropriate tools based on the specific analysis requirements",
                "2. Include quality control steps suitable for the data type",
                "3. Create a logical directory structure that matches the analysis flow",
                "4. Store intermediate files in organized directories",
                "5. Generate comprehensive QC reports",
                "6. Document all parameters and decisions",
            ],
        }

    def _detect_workflow_type(self, prompt: str) -> Tuple[str, Dict[str, Any]]:
        """Detect workflow type from prompt.

        Uses keyword scoring to pick the best predefined workflow, then
        verifies that any primary tools explicitly named in the prompt are
        compatible with that workflow's tool list.  If the user asked for
        tools the matched workflow doesn't include, we fall back to a
        "custom" workflow so the LLM has full freedom.

        Returns:
            Tuple containing:
            - workflow_type: String identifier for the workflow
            - config: Dictionary containing workflow configuration
              For custom workflows, this includes base templates that can be modified
        """
        prompt_lower = prompt.lower()

        # Score each workflow type based on keyword matches
        scores = {}
        for wf_type, config in self.WORKFLOW_TYPES.items():
            score = sum(1 for kw in config["keywords"] if kw in prompt_lower)
            scores[wf_type] = score

        # Get workflow type with highest score
        best_match = max(scores.items(), key=lambda x: x[1])

        # If no strong match (score of 0 or 1), return custom workflow template
        if best_match[1] <= 1:
            return "custom", self._custom_workflow_config()

        # ── Tool-compatibility guard ────────────────────────────────
        # If the prompt explicitly names primary analysis tools that are NOT
        # in the matched workflow's tool list, the keyword match is
        # misleading (e.g. prompt says "align with STAR" but keyword scoring
        # picked rna_seq_kallisto because of "RNA-seq").  Fall back to
        # "custom" so the LLM can use the tools the user actually asked for.
        #
        # Sibling tools that share a CLI (macs2 ↔ macs3, …) are canonicalised
        # via ``_TOOL_EQUIVALENCE`` so the guard does not trip on a name
        # difference that has no semantic effect on the plan.
        mentioned = self._detect_mentioned_tools(prompt)
        if mentioned:
            wf_tools = {t.lower() for t in
                        self.WORKFLOW_TYPES[best_match[0]].get("tools", [])}
            # Only check primary/specific tools — ignore generic ones that
            # appear in many workflows (fastqc, multiqc, samtools …)
            _GENERIC = {"fastqc", "multiqc", "samtools", "picard", "bedtools",
                        "deeptools", "trim_galore"}
            specific_mentioned = mentioned - _GENERIC
            specific_workflow = wf_tools - _GENERIC
            canon_mentioned = {self._TOOL_EQUIVALENCE.get(t, t)
                               for t in specific_mentioned}
            canon_workflow = {self._TOOL_EQUIVALENCE.get(t, t)
                              for t in specific_workflow}
            if canon_mentioned and not canon_mentioned.issubset(canon_workflow):
                self.logger.info(
                    "Tool-compatibility guard: prompt mentions %s but %s "
                    "only provides %s — falling back to custom",
                    specific_mentioned, best_match[0], specific_workflow,
                )
                return "custom", self._custom_workflow_config()

        return best_match[0], self.WORKFLOW_TYPES[best_match[0]]

    def _llm_timeout_seconds(self) -> float:
        """Resolve per-call timeout; env wins (set by benchmark ``set_provider``)."""
        raw = os.environ.get("LLM_TIMEOUT_SECONDS")
        if raw:
            return float(raw)
        return float(getattr(settings, "LLM_TIMEOUT_SECONDS", 300))

    async def _await_llm(self, coro):
        """Run an LLM provider coroutine with a configurable timeout."""
        timeout = self._llm_timeout_seconds()
        try:
            return await asyncio.wait_for(coro, timeout=timeout)
        except asyncio.TimeoutError:
            self.logger.error(
                "LLM API call timed out after %.0fs (provider=%s)",
                timeout, settings.LLM_PROVIDER,
            )
            raise

    async def _call_openai(
        self, messages: List[Dict[str, str]], model: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> str:
        """Call the configured LLM provider with retry / fallback logic.

        Despite the legacy name, this now routes through whichever provider
        is configured (OpenAI, Anthropic, Google, Ollama).

        Parameters
        ----------
        timeout : float, optional
            Override ``LLM_TIMEOUT_SECONDS`` for this call only.
        """
        effective = timeout if timeout is not None else self._llm_timeout_seconds()
        try:
            resp = await asyncio.wait_for(
                self.provider.chat(messages, model=model),
                timeout=effective,
            )
            self.logger.info("LLM call succeeded (provider=%s)", settings.LLM_PROVIDER)
            return resp.content
        except asyncio.TimeoutError:
            self.logger.error(
                "LLM API call timed out after %.0fs (provider=%s)",
                effective, settings.LLM_PROVIDER,
            )
            raise
        except Exception as e:
            error_msg = str(e)
            if "insufficient_quota" in error_msg:
                self.logger.error("API quota exceeded – check billing. %s", error_msg)
            elif "model_not_found" in error_msg:
                self.logger.error("Model not found – check LLM_MODEL setting. %s", error_msg)
            else:
                self.logger.error("LLM API call failed: %s", error_msg)
            raise

    async def _call_openai_stream(
        self,
        messages: List[Dict[str, Any]],
        **kwargs,
    ):
        """Stream tokens from the configured LLM provider.

        Yields text chunks as they arrive.
        """
        async for token in self.provider.stream(messages):
            yield token

    def _clean_llm_response(self, response: str) -> str:
        """Clean LLM response and attempt to repair truncated JSON.

        Handles markdown fences, language identifiers, trailing garbage,
        and truncated JSON (missing closing brackets/braces).
        """
        text = response.strip()

        # Strip markdown code fences
        if "```" in text:
            # Extract content between first and last ```
            first = text.find("```")
            after_first_nl = text.find("\n", first)
            last = text.rfind("```")
            if after_first_nl != -1 and last > after_first_nl:
                text = text[after_first_nl + 1:last].strip()
            elif after_first_nl != -1:
                text = text[after_first_nl + 1:].strip()

        # Strip leading language tag (json, JSON, etc.)
        if text.lower().startswith("json"):
            text = text[4:].strip()

        # Find the outermost JSON object
        brace_start = text.find("{")
        if brace_start == -1:
            return text
        text = text[brace_start:]

        # Try parsing as-is first
        try:
            json.loads(text)
            return text
        except json.JSONDecodeError:
            pass

        # Trim trailing garbage after the last } or ]
        for i in range(len(text) - 1, -1, -1):
            if text[i] in ('}', ']'):
                candidate = text[:i + 1]
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    break

        # Repair truncated JSON by closing open brackets/braces
        repaired = self._repair_truncated_json(text)
        try:
            json.loads(repaired)
            self.logger.warning("Repaired truncated JSON from LLM response")
            return repaired
        except json.JSONDecodeError:
            pass

        return text

    @staticmethod
    def _repair_truncated_json(text: str) -> str:
        """Best-effort repair of JSON truncated mid-stream.

        Walks the string tracking open braces/brackets and string state,
        then appends the necessary closing tokens.
        """
        stack: list[str] = []
        in_string = False
        escape = False

        for ch in text:
            if escape:
                escape = False
                continue
            if ch == '\\' and in_string:
                escape = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch in ('{', '['):
                stack.append('}' if ch == '{' else ']')
            elif ch in ('}', ']'):
                if stack and stack[-1] == ch:
                    stack.pop()

        # If we're inside a string, close it
        if in_string:
            text += '"'

        # Strip trailing comma (invalid before a closing bracket)
        stripped = text.rstrip()
        if stripped.endswith(','):
            text = stripped[:-1]

        # Append missing closers in reverse order
        text += ''.join(reversed(stack))
        return text

    async def _suggest_tool_resources(
        self, tool_name: str, tool_description: str = ""
    ) -> Dict[str, str]:
        """Use LLM to suggest appropriate resource profile for unknown tools."""
        common_tools = {
            # Bioinformatics tools
            "fastqc": {"profile": "minimal", "reason": "Lightweight QC tool"},
            "multiqc": {"profile": "minimal", "reason": "Report aggregation"},
            "kallisto_index": {"profile": "high_memory", "reason": "Indexing requires memory"},
            "kallisto_quant": {"profile": "multi_thread", "reason": "Quantification benefits from parallelization"},
            "kallisto": {"profile": "multi_thread", "reason": "Quantification benefits from parallelization"},
            "salmon": {"profile": "multi_thread", "reason": "Quasi-mapping is CPU-intensive"},
            "hisat2": {"profile": "multi_thread", "reason": "Read alignment is CPU-intensive"},
            "star": {"profile": "high_memory_parallel", "reason": "STAR requires large memory for genome index"},
            "bwa": {"profile": "multi_thread", "reason": "Alignment is CPU-intensive"},
            "bowtie2": {"profile": "multi_thread", "reason": "Alignment is CPU-intensive"},
            "samtools": {"profile": "default", "reason": "BAM processing"},
            "bedtools": {"profile": "default", "reason": "Interval operations"},
            "picard": {"profile": "high_memory", "reason": "Java-based, needs heap"},
            "gatk": {"profile": "high_memory_parallel", "reason": "Variant calling is resource-intensive"},
            "bcftools": {"profile": "default", "reason": "VCF processing"},
            "macs3": {"profile": "high_memory", "reason": "Peak calling"},
            "macs2": {"profile": "high_memory", "reason": "Peak calling (legacy — prefer macs3)"},
            "trimmomatic": {"profile": "multi_thread", "reason": "Read trimming"},
            "trim_galore": {"profile": "default", "reason": "Lightweight trimming wrapper"},
            "cutadapt": {"profile": "default", "reason": "Adapter trimming"},
            "featurecounts": {"profile": "multi_thread", "reason": "Read counting"},
            "htseq": {"profile": "default", "reason": "Read counting"},
            "deseq2": {"profile": "high_memory", "reason": "Statistical testing in R"},
            "cellranger": {"profile": "high_memory_parallel", "reason": "Single-cell pipeline"},
            "prefetch": {"profile": "minimal", "reason": "SRA download utility"},
            "fasterq-dump": {"profile": "multi_thread", "reason": "Parallel FASTQ conversion"},
            # Shell / filesystem primitives -- never need an LLM call
            "mkdir": {"profile": "minimal", "reason": "Filesystem operation"},
            "ls": {"profile": "minimal", "reason": "Filesystem operation"},
            "find": {"profile": "minimal", "reason": "Filesystem operation"},
            "cat": {"profile": "minimal", "reason": "Filesystem operation"},
            "cp": {"profile": "minimal", "reason": "Filesystem operation"},
            "mv": {"profile": "minimal", "reason": "Filesystem operation"},
            "rm": {"profile": "minimal", "reason": "Filesystem operation"},
            "ln": {"profile": "minimal", "reason": "Filesystem operation"},
            "chmod": {"profile": "minimal", "reason": "Filesystem operation"},
            "head": {"profile": "minimal", "reason": "Filesystem operation"},
            "tail": {"profile": "minimal", "reason": "Filesystem operation"},
            "wc": {"profile": "minimal", "reason": "Filesystem operation"},
            "grep": {"profile": "minimal", "reason": "Text search"},
            "awk": {"profile": "minimal", "reason": "Text processing"},
            "sed": {"profile": "minimal", "reason": "Text processing"},
            "sort": {"profile": "minimal", "reason": "Text processing"},
            "cut": {"profile": "minimal", "reason": "Text processing"},
            "echo": {"profile": "minimal", "reason": "Shell built-in"},
            "touch": {"profile": "minimal", "reason": "Filesystem operation"},
            "tar": {"profile": "minimal", "reason": "Archive operation"},
            "gzip": {"profile": "minimal", "reason": "Compression"},
            "gunzip": {"profile": "minimal", "reason": "Decompression"},
            "wget": {"profile": "minimal", "reason": "File download"},
            "curl": {"profile": "minimal", "reason": "File download"},
            "create_directories": {"profile": "minimal", "reason": "Filesystem operation"},
            "create": {"profile": "minimal", "reason": "Filesystem operation"},
            "download": {"profile": "minimal", "reason": "File download"},
            "install": {"profile": "minimal", "reason": "Package installation"},
        }

        # Match by exact name first, then by the base (before first underscore)
        tool_lower = tool_name.lower()
        match = common_tools.get(tool_lower)
        if not match:
            tool_base = tool_lower.split("_")[0] if "_" in tool_lower else tool_lower
            match = common_tools.get(tool_base)
        if match:
            return {
                "profile_name": match["profile"],
                "reasoning": match["reason"],
                "suggested_time_min": 60,
            }

        # For unknown tools, ask LLM
        prompt = f"""
Analyze this bioinformatics tool and suggest computational resources.
Tool: {tool_name}
Description: {tool_description}

Choose ONE resource profile from:
- minimal (1 CPU, 2GB RAM): For lightweight tasks
- default (1 CPU, 4GB RAM): For standard preprocessing
- high_memory (1 CPU, 32GB RAM): For memory-intensive tasks
- multi_thread (8 CPUs, 16GB RAM): For parallel tasks
- high_memory_parallel (8 CPUs, 64GB RAM): For heavy processing

Return a JSON object in this EXACT format:
{{
    "profile_name": "chosen_profile",
    "reasoning": "brief explanation",
    "suggested_time_min": estimated_minutes
}}
"""
        try:
            messages = [
                {
                    "role": "system",
                    "content": "You are a bioinformatics resource allocation expert. Return ONLY the JSON object, nothing else.",
                },
                {"role": "user", "content": prompt},
            ]

            response = await self._call_openai(messages)

            # Clean the response
            cleaned_response = self._clean_llm_response(response)

            # Ensure we get valid JSON
            try:
                suggestion = json.loads(cleaned_response)
                # Validate the response
                required_fields = ["profile_name", "reasoning", "suggested_time_min"]
                valid_profiles = [
                    "minimal",
                    "default",
                    "high_memory",
                    "multi_thread",
                    "high_memory_parallel",
                ]

                if not all(field in suggestion for field in required_fields):
                    raise ValueError("Missing required fields in LLM response")

                if suggestion["profile_name"] not in valid_profiles:
                    raise ValueError(
                        f"Invalid profile name: {suggestion['profile_name']}"
                    )

                return suggestion

            except json.JSONDecodeError:
                self.logger.warning(
                    f"Invalid JSON response from LLM for {tool_name}. Response: {response}"
                )
                raise

        except Exception as e:
            # Fallback based on tool name patterns
            if any(x in tool_name.lower() for x in ["index", "build"]):
                return {
                    "profile_name": "high_memory",
                    "reasoning": "Indexing typically needs more memory",
                    "suggested_time_min": 120,
                }
            elif any(x in tool_name.lower() for x in ["align", "map", "quant"]):
                return {
                    "profile_name": "multi_thread",
                    "reasoning": "Alignment/quantification benefits from multiple cores",
                    "suggested_time_min": 90,
                }
            elif any(x in tool_name.lower() for x in ["qc", "check", "stat"]):
                return {
                    "profile_name": "minimal",
                    "reasoning": "QC tasks usually need minimal resources",
                    "suggested_time_min": 30,
                }
            else:
                return {
                    "profile_name": "default",
                    "reasoning": "Using safe default profile",
                    "suggested_time_min": 60,
                }

    async def _fetch_plan_json(
        self,
        messages: List[Dict[str, str]],
        prompt: str,
        matched_files: List[str],
        dag_aware: bool,
    ) -> Dict[str, Any]:
        """Fetch a workflow plan as JSON, with three fallback strategies.

        1. Structured-output call against the appropriate schema
           (``WorkflowPlanSchema`` for DAG-aware, ``WorkflowPlanSchemaNoDAG``
           for the ablation arm).
        2. Plain chat + ``_clean_llm_response`` regex repair.
        3. Last-ditch shorter prompt asking only for the minimal field
           set required by the runtime.

        Raises the most-recent error if all three attempts fail.

        Extracted from the body of ``generate_workflow_plan`` so the
        completeness-reflection loop can call it once per retry without
        duplicating the fallback logic.
        """
        workflow_plan: Optional[Dict[str, Any]] = None
        last_err: Optional[Exception] = None

        try:
            schema_cls = (
                WorkflowPlanSchema if dag_aware else WorkflowPlanSchemaNoDAG
            )
            schema = to_json_schema(schema_cls)
            resp = await self._await_llm(
                self.provider.chat_structured(messages, schema)
            )
            workflow_plan = (
                json.loads(resp.content) if isinstance(resp.content, str) else resp.content
            )
        except Exception as structured_err:
            self.logger.debug(
                "Structured output failed (%s), trying plain chat", structured_err,
            )
            last_err = structured_err

        if workflow_plan is None:
            try:
                response = await self._call_openai(messages)
                cleaned = self._clean_llm_response(response)
                workflow_plan = json.loads(cleaned)
            except (json.JSONDecodeError, Exception) as parse_err:
                self.logger.debug(
                    "First plain-chat parse failed (%s), retrying", parse_err,
                )
                last_err = parse_err

        if workflow_plan is None:
            try:
                _retry_keys = (
                    "name, command, dependencies" if dag_aware else "name, command"
                )
                retry_messages = [
                    messages[0],
                    {"role": "user", "content": (
                        f"Generate a workflow plan as a JSON object for: {prompt}\n"
                        f"Input files: {matched_files}\n"
                        "Return JSON with keys: workflow_type (string), "
                        f"steps (array of objects with {_retry_keys}). "
                        "Return ONLY valid JSON, no markdown."
                    )},
                ]
                response = await self._call_openai(retry_messages)
                cleaned = self._clean_llm_response(response)
                workflow_plan = json.loads(cleaned)
            except Exception as retry_err:
                self.logger.error("All JSON parse attempts failed")
                raise last_err or retry_err

        return workflow_plan

    # ── Who wrote each step ─────────────────────────────────────
    def _note_model_steps(self, steps: Any, *, revised: bool = False) -> None:
        """Remember the names of steps whose commands a model wrote."""
        written = self.__dict__.setdefault("_model_written", set())
        rev = self.__dict__.setdefault("_model_revised", set())
        for s in steps or []:
            if isinstance(s, dict) and s.get("name"):
                (rev if revised else written).add(s["name"])

    # Helper commands that ask a model to write a script when the step runs.
    _RUNTIME_MODEL_HELPERS = ("flowagent.utils.generate_deseq2_script",)

    def step_provenance(self, steps: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Say, for each step of a plan, what a model contributed to it.

        ``written_by`` is ``model`` when the command text came from a
        language model and ``builder`` when fixed code in this package
        assembled it (the GEO download and quantification builders,
        injected reference downloads). A builder step can still depend on
        a model, and ``model_contribution`` says how: ``command`` (the
        model wrote it), ``values`` (the fixed command carries values a
        model extracted from the request, such as the two condition
        labels), ``script at run time`` (the fixed command asks a model to
        write a script, which a later step runs) or ``none``.
        ``revised_by_model`` marks a step of either kind that a model
        rewrote before execution (the download-address check).

        The record is kept beside the plan rather than on the steps, so
        that nothing shown to a model during planning changes.
        """
        written = self.__dict__.get("_model_written", set())
        revised = self.__dict__.get("_model_revised", set())
        values = self.__dict__.get("_model_values", set())
        rows = []
        for s in steps or []:
            if not isinstance(s, dict):
                continue
            name = s.get("name", "?")
            command = str(s.get("command") or "")
            if name in written:
                by, contribution = "model", "command"
            elif any(h in command for h in self._RUNTIME_MODEL_HELPERS):
                by, contribution = "builder", "script at run time"
            elif name in values:
                by, contribution = "builder", "values"
            else:
                by, contribution = "builder", "none"
            rows.append({"name": name, "written_by": by, "model_contribution": contribution,
                         "revised_by_model": name in revised})
        n_model = sum(r["written_by"] == "model" for r in rows)
        return {"steps": rows, "n_steps": len(rows), "n_model": n_model, "n_builder": len(rows) - n_model,
                "n_builder_with_model_content": sum(r["written_by"] == "builder" and r["model_contribution"] != "none" for r in rows),
                "n_revised_by_model": sum(r["revised_by_model"] for r in rows)}

    async def generate_workflow_plan(
        self, prompt: str, *, context: Optional[PipelineContext] = None,
    ) -> Dict[str, Any]:
        """Generate a workflow plan and record who wrote each step.

        The plan carries ``_provenance`` (see :meth:`step_provenance`).
        """
        self._model_written = set()
        self._model_revised = set()
        self._model_values = set()
        plan = await self._plan_workflow(prompt, context=context)
        if isinstance(plan, dict) and isinstance(plan.get("steps"), list):
            plan["_provenance"] = self.step_provenance(plan["steps"])
        return plan

    async def _plan_workflow(
        self, prompt: str, *, context: Optional[PipelineContext] = None,
    ) -> Dict[str, Any]:
        """Generate a workflow plan from a prompt.

        Parameters
        ----------
        context : PipelineContext, optional
            Pre-gathered planning context (organism, references, input files).
            When supplied the method skips its own file-scanning and injects
            reference information (including download steps) into the plan.
        """
        try:
            # Check for invalid prompt type
            if not isinstance(prompt, str):
                raise TypeError(f"Prompt must be a string, got {type(prompt).__name__}")
                
            # Extract file patterns and relationships using LLM
            file_info = await self._extract_file_patterns(prompt)
            
            # Check if this is a GEO download request
            geo_accession = file_info.get("geo_accession")

            # If a PipelineContext was provided, prefer its input_files
            if context and context.input_files:
                matched_files = list(context.input_files)
            else:
                # Find files matching the patterns
                matched_files = []
                for pattern in file_info["patterns"]:
                    matched_files.extend(glob.glob(pattern))

                # Fallback: if LLM patterns found nothing, scan cwd for
                # bioinformatics files with common (and uncommon) extensions.
                if not matched_files and not geo_accession:
                    _fallback_globs = [
                        "*.fastq.gz", "*.fq.gz", "*.fastq.bz2", "*.fq.bz2",
                        "*.fastq.*.gz",   # e.g. sample.fastq.1.gz
                        "*.fq.*.gz",
                        "*.fastq", "*.fq",
                        "*.bam", "*.sam", "*.cram",
                        "*.sra",
                    ]
                    for pat in _fallback_globs:
                        matched_files.extend(glob.glob(pat))
                    if matched_files:
                        matched_files = sorted(set(matched_files))
                        self.logger.info(
                            "LLM patterns missed files; fallback scan found %d file(s): %s",
                            len(matched_files), matched_files[:6],
                        )

            # If no files found and we have a GEO accession, we'll create a download workflow
            if not matched_files and geo_accession:
                self.logger.info(f"No local files found. Creating GEO download workflow for {geo_accession}")
                workflow_plan = await self._create_geo_download_workflow(geo_accession, prompt, file_info)
                
                # Check if the user wants to analyze the data after downloading
                prompt_lower = prompt.lower()
                analysis_keywords = ["analyze", "analysis", "run", "kallisto", "hisat", "star", "salmon", "quantify"]
                
                if any(keyword in prompt_lower for keyword in analysis_keywords) and "only download" not in prompt_lower and "just download" not in prompt_lower:
                    workflow_plan = await self._add_analysis_steps_to_geo_workflow(workflow_plan, prompt, file_info)
                
                return workflow_plan
            
            # If no files found and no GEO accession, raise an error
            # Special case for empty prompt in test environment
            if not matched_files:
                if not prompt or prompt.strip() == "":
                    enhanced_prompt = ""
                    messages = [
                        {
                            "role": "system",
                            "content": "You are a bioinformatics workflow expert. Return only valid JSON.",
                        },
                        {"role": "user", "content": enhanced_prompt},
                    ]
                    
                    response = await self._call_openai(messages)
                    workflow_plan = json.loads(self._clean_llm_response(response))
                    if isinstance(workflow_plan, dict):
                        self._note_model_steps(workflow_plan.get("steps"))
                    return workflow_plan

                # Last resort: no GEO accession in the prompt and no
                # local files match. Ask the LLM to infer where the
                # data could be downloaded from based on the dataset
                # name — covers 10X Genomics public datasets, ENCODE,
                # GIAB / NIST, 1000 Genomes, TCGA/GDC, ArrayExpress,
                # and other public repos the LLM knows from training
                # data. If the LLM can't identify a source, raise a
                # clean error so the user knows to stage manually.
                self.logger.info(
                    "No local files + no GEO accession — asking LLM "
                    "to infer the data source from the prompt."
                )
                workflow_plan = await self._create_inferred_download_workflow(
                    prompt, file_info,
                )
                if workflow_plan is not None:
                    return workflow_plan
                patterns_str = ", ".join(file_info["patterns"])
                raise ValueError(
                    f"Could not infer a download source from the prompt "
                    f"and no local files match patterns: {patterns_str}. "
                    f"Either stage the data manually under raw_data/ or "
                    f"include a recognised accession (GSE…, ENCSR…) in "
                    f"the prompt."
                )

            self.logger.info(f"Found input files: {matched_files}")

            # Detect workflow type
            workflow_type, workflow_config = self._detect_workflow_type(prompt)
            self.logger.info(f"Detected workflow type: {workflow_type}")

            # Create directory structure command
            dir_structure = " ".join(workflow_config["dir_structure"])
            mkdir_command = f"mkdir -p {dir_structure}"

            # A keyword-matched template is mandatory only when the prompt
            # names a compatible primary tool; see _template_is_binding.
            _template_binding = self._template_is_binding(prompt, workflow_type)
            from .tool_hint_flags import template_mode as _template_mode
            if (not _template_binding and workflow_type != "custom"
                    and _template_mode() == "open"):
                # No tool was named: plan freely instead of showing a
                # recipe the model would anchor on.
                self.logger.info(
                    "Template '%s' not shown (no tool named; template mode "
                    "'open'); planning as a custom workflow", workflow_type)
                workflow_type, workflow_config = "custom", self._custom_workflow_config()
                dir_structure = " ".join(workflow_config["dir_structure"])
                mkdir_command = f"mkdir -p {dir_structure}"

            # Prepare workflow-specific instructions
            if workflow_type == "custom":
                tool_instructions = """
You are designing a custom bioinformatics workflow. Please:
1. Analyze the input files and requirements carefully
2. Suggest appropriate tools and methods based on the specific needs
3. Create a logical directory structure that matches the analysis flow
4. Include necessary quality control and validation steps
5. Follow best practices for the given analysis type
6. Document any assumptions or requirements

The base directory structure can be modified to better suit the analysis:
- raw_data: Store input files
- processed_data: Store intermediate processing results
- qc: Quality control reports and metrics
- analysis: Main analysis outputs
- output: Final results and reports
"""
            elif not _template_binding:
                tool_instructions = f"""The request does not name specific tools. A default recipe for the '{workflow_type}' assay family is shown below. First decide whether it fits the data type, sequencing technology, library type and analysis goal described in the task. If it fits, follow it. If it does not, choose the established tools that are appropriate for the task instead and set "workflow_type" to a short label for the workflow you chose. In both cases use the input file name (without extension) as the output name:
{json.dumps(workflow_config['rules'], indent=4)}

Important:
1. Use the input file name (without extension) as the sample name in output paths
2. For paired-end data, use the common prefix of read1/read2 as the sample name
3. Maintain consistent sample names across all analysis steps
4. Ensure output directories match the input sample names"""
            else:
                tool_instructions = f"""Use these specific tool commands, and ensure to use the input file name (without extension) as the output name:
{json.dumps(workflow_config['rules'], indent=4)}

Important:
1. Use the input file name (without extension) as the sample name in output paths
2. For paired-end data, use the common prefix of read1/read2 as the sample name
3. Maintain consistent sample names across all analysis steps
4. Ensure output directories match the input sample names"""

            # Add specific instructions for dependency specification.
            #
            # ABLATION: when ``LLM_DAG_AWARE`` is False the planner
            # never tells the LLM about the dependency graph -- it only
            # asks for a flat ordered list of steps. See
            # benchmarks/bench_ablation.py for the planning-only A/B that
            # uses this branch.
            #
            # Read settings freshly here so per-cell env-var mutations made
            # by the benchmark harness (``runner.set_provider`` style) are
            # picked up instead of the module-scoped snapshot taken at
            # first import.
            _live_settings = Settings()
            _dag_aware = _live_settings.LLM_DAG_AWARE

            # Tool-name allowlist hint (todo T3 in the architecture review).
            # Restrict the planner to tools that actually belong in this
            # workflow type so the LLM can't drift into a forbidden tool
            # family (the empirical chip_seq → kraken2 failure mode).
            #
            # The list is a binding allowlist only when the template is
            # binding (the prompt named a compatible tool). Otherwise it is
            # advisory: the per-workflow lists are short and cannot cover
            # every assay, so presenting them as exhaustive steers the
            # model away from the correct tool whenever the right one is
            # not listed. ``FLOWAGENT_TOOL_HINT=strict`` restores the old
            # always-allowlist behaviour.
            from .tool_hint_flags import tool_hint_mode

            _hint_mode = tool_hint_mode()
            if _hint_mode == "off":
                _tool_hint_block = ""
            else:
                _tool_hint_list = self._tool_hint_for_workflow_type(workflow_type)
                if _hint_mode == "strict" or _template_binding:
                    _tool_hint_block = (
                        "Valid tool names for this workflow (pick from this list; do "
                        "NOT invent tool names or substitute siblings):\n"
                        f"  {', '.join(_tool_hint_list)}"
                    )
                else:
                    _tool_hint_block = (
                        "Commonly used tools (examples only; this list is NOT "
                        "exhaustive):\n"
                        f"  {', '.join(_tool_hint_list)}\n"
                        "Use whichever established, real tool is most appropriate "
                        "for the task, whether or not it appears above. Do NOT "
                        "invent tool names."
                    )

            # GEO metadata block (todo T5). When the prompt names a GSE
            # accession and the live-catalog resolver fetched its NCBI
            # metadata, surface organism / experiment-type / title to the
            # planner so it doesn't have to recall those from training
            # data. Empty string when no metadata is available so the
            # template substitution is a no-op.
            _geo_meta = file_info.get("geo_metadata") or {}
            if _geo_meta:
                _geo_block_lines = [
                    f"GEO accession {_geo_meta.get('accession', '?')} "
                    "(resolved from NCBI):",
                ]
                for label, key in (
                    ("organism", "organism"),
                    ("type", "type"),
                    ("platform", "platform"),
                    ("title", "title"),
                ):
                    val = _geo_meta.get(key, "")
                    if val:
                        # Truncate the title to keep the prompt small;
                        # full text is in file_info['geo_metadata'] if
                        # any caller wants it.
                        if len(val) > 200:
                            val = val[:197] + "..."
                        _geo_block_lines.append(f"  {label}: {val}")
                _geo_metadata_block = "\n".join(_geo_block_lines) + "\n"
            else:
                _geo_metadata_block = ""

            if _dag_aware:
                _kind_values = ", ".join(k.value for k in StepKind)
                enhanced_prompt = f"""
You are a bioinformatics workflow expert. Generate a workflow plan as a JSON object with the following structure:
{{
    "workflow_type": "{workflow_type}",
    "steps": [
        {{
            "name": "step_name",
            "command": "command_to_execute",
            "dependencies": ["dependent_step_name1"],
            "outputs": ["expected_output1"],
            "kind": "align"
        }}
    ]
}}

Available input files: {matched_files}
Task: {prompt}

{_geo_metadata_block}{_tool_hint_block}

Rules:
1. First step MUST be directory creation with this EXACT command:
   "{mkdir_command}"

2. {tool_instructions}

3. Dependencies must form a valid DAG (no cycles)
4. Each step needs a unique name
5. Process each file individually, no wildcards
6. The bioinformatics tool (fastqc, kallisto, multiqc, etc.) MUST be the first token of the command. Do not prepend 'mkdir -p' or other shell prefixes; rely on the directory-creation step instead. The only exception is a tool that is a library rather than an executable (an R/Bioconductor or Python package): invoke it through its interpreter, e.g. Rscript -e '...' or python -m <module>, and never write a package name as if it were a command.
7. For multiqc, always pass '-f' (force overwrite) and '-n multiqc_report' (fixed filename) so re-runs produce the same output path.
8. Return ONLY the JSON object, no markdown formatting or other text
9. Each step MUST carry a "kind" field labelling its structural role.
   Valid values (pick the most specific one that fits): {_kind_values}.
   Structural rules the planner enforces post-hoc:
     - every alignment step ("kind": "align") needs an "index" or "download" ancestor;
     - every "download" step must have a downstream consumer;
     - "quantify" / "call" / "de" steps must feed a "report" descendant or be DAG sinks;
     - the DAG must be weakly connected and have at least one terminal sink.
   Use "other" only for setup/glue (e.g. mkdir).
"""
            else:
                enhanced_prompt = f"""
You are a bioinformatics workflow expert. Generate a workflow plan as a JSON object with the following structure:
{{
    "workflow_type": "{workflow_type}",
    "steps": [
        {{
            "name": "step_name",
            "command": "command_to_execute",
            "outputs": ["expected_output1"]
        }}
    ]
}}

Available input files: {matched_files}
Task: {prompt}

{_geo_metadata_block}{_tool_hint_block}

Rules:
1. First step MUST be directory creation with this EXACT command:
   "{mkdir_command}"

2. {tool_instructions}

3. Each step needs a unique name
4. List steps in the order they must run (top-to-bottom). Each step is executed sequentially.
5. Process each file individually, no wildcards
6. The bioinformatics tool (fastqc, kallisto, multiqc, etc.) MUST be the first token of the command. Do not prepend 'mkdir -p' or other shell prefixes; rely on the directory-creation step instead. The only exception is a tool that is a library rather than an executable (an R/Bioconductor or Python package): invoke it through its interpreter, e.g. Rscript -e '...' or python -m <module>, and never write a package name as if it were a command.
7. For multiqc, always pass '-f' (force overwrite) and '-n multiqc_report' (fixed filename) so re-runs produce the same output path.
8. Return ONLY the JSON object, no markdown formatting or other text
"""

            # Add resource management instructions to the prompt
            resource_instructions = """
Resource Management Rules:
1. Each task must specify resource requirements and include a brief description
2. Consider input data size for resource scaling
3. Available resource profiles:
   - minimal (1 CPU, 2GB RAM): For lightweight tasks
   - default (1 CPU, 4GB RAM): For standard preprocessing
   - high_memory (1 CPU, 32GB RAM): For memory-intensive tasks
   - multi_thread (8 CPUs, 16GB RAM): For parallel tasks
   - high_memory_parallel (8 CPUs, 64GB RAM): For heavy processing

4. For unknown tools, provide:
   - Brief description of the tool's purpose
   - Expected computational characteristics (CPU, memory, I/O intensive)
   - Any parallelization capabilities
   - Typical input data sizes and types

5. Resource scaling:
   - Large BAM files (>10GB): 1.5x memory, 2x time
   - Large FASTQ files (>20GB): 1.2x memory, 1.5x time
"""

            # Inject reference context so the LLM uses correct paths
            _ref_supplement = ""
            if context:
                from .pipeline_planner import context_to_prompt_supplement
                _ref_supplement = "\nReference files:\n" + context_to_prompt_supplement(context)

            # Update the enhanced prompt with resource instructions
            enhanced_prompt = f"""
{enhanced_prompt}

{resource_instructions}
{_ref_supplement}
"""
            _os_hint = ""
            if platform.system() == "Darwin":
                _os_hint = (
                    " The host is macOS; use BSD-compatible shell commands"
                    " (no GNU extensions like find -printf)."
                    " IMPORTANT: wget is NOT available on macOS by default."
                    " Always use 'curl -fSL -o <file> <url>' instead of wget for downloads."
                )
            elif platform.system() == "Linux":
                _os_hint = (
                    " The host is Linux."
                    " Prefer curl over wget for downloads to maximise portability"
                    " (use 'curl -fSL -o <file> <url>')."
                )

            messages = [
                {
                    "role": "system",
                    "content": f"You are a bioinformatics workflow expert. Return only valid JSON.{_os_hint}",
                },
                {"role": "user", "content": enhanced_prompt},
            ]

            # Reflection loop (DAG-Plan style; arXiv:2406.09953):
            #
            # After the LLM emits a plan we run domain-specific structural
            # checks (``flowagent.core.completeness``). If they fail and
            # ``LLM_COMPLETENESS_REFLECT`` is enabled, we append the
            # failure list to the conversation and ask the LLM to
            # regenerate, up to ``LLM_COMPLETENESS_MAX_RETRIES`` times.
            # The most recent plan is returned regardless; the verdict is
            # surfaced as ``plan["_completeness"]`` so the benchmark
            # harness can score completeness pass-rate per cell.
            from .completeness import (
                fill_missing_kinds,
                normalize_plan_steps,
                render_completeness_feedback,
                validate_workflow_completeness,
            )

            # Completeness is defined over dependency edges. With the
            # dependency schema off a plan has no edges, so it can never
            # satisfy the rules and the reflection loop would run to its
            # limit asking for fixes the schema cannot express; the last
            # retry is then kept whatever its quality (in December 2026
            # this produced one-step plans in 19-35% of schema-off runs for
            # two models). Reflection is therefore skipped in that mode.
            do_reflect = bool(_live_settings.LLM_COMPLETENESS_REFLECT) and _dag_aware
            max_retries = max(0, int(_live_settings.LLM_COMPLETENESS_MAX_RETRIES))

            workflow_plan: Optional[Dict[str, Any]] = None
            last_failures: List[str] = []
            attempts_done = 0
            attempt_messages = list(messages)

            for attempt in range(max_retries + 1):
                attempts_done = attempt + 1

                # ── Fetch JSON from LLM (3-attempt fallback) ────────
                workflow_plan = await self._fetch_plan_json(
                    attempt_messages, prompt, matched_files, _dag_aware,
                )

                # ── Defensive normalisation: drop non-dict step entries.
                # Opus/Gemini regex-repair fallbacks occasionally surface
                # plans where ``steps`` is a mix of strings + dicts; left
                # unhandled, the very next ``step.get(...)`` call
                # (DAG-blind dep-injection, reference-download merge,
                # fill_missing_kinds, _update_rule_resources) raises
                # AttributeError and discards the entire plan. Salvaging
                # the dict subset preserves 19/20 valid steps instead.
                normalize_plan_steps(workflow_plan, logger=self.logger)
                self._model_written = set()
                self._note_model_steps(workflow_plan.get("steps"))

                # ── DAG-blind ablation: inject empty dependency lists
                # so downstream code (DAG construction, benchmark
                # ``dag_valid``) sees a trivially valid DAG. The
                # ``dag_edge_density`` metric in the benchmark harness
                # will confirm the ablation took effect.
                if not _dag_aware:
                    for step in workflow_plan.get("steps", []):
                        step["dependencies"] = []

                # ── Prepend reference-download steps when context asks
                # for them. Idempotent across reflection retries: name
                # collisions are filtered before re-inserting.
                if context:
                    from .pipeline_planner import build_reference_download_steps
                    dl_steps = build_reference_download_steps(context)
                    if dl_steps:
                        dl_names = {s["name"] for s in dl_steps}
                        existing = workflow_plan.get("steps", [])
                        existing = [s for s in existing if s.get("name") not in dl_names]
                        for step in existing:
                            cmd_lower = (step.get("command") or "").lower()
                            name_lower = (step.get("name") or "").lower()
                            needs_ref = any(kw in cmd_lower for kw in [
                                "index", "genome", "reference/", "transcriptome", "genes.gtf",
                            ]) or any(kw in name_lower for kw in [
                                "index", "genome",
                            ])
                            if needs_ref:
                                deps = step.get("dependencies", [])
                                for dl_name in dl_names:
                                    if dl_name not in deps:
                                        deps.append(dl_name)
                                step["dependencies"] = deps
                        workflow_plan["steps"] = dl_steps + existing

                # ── Heuristic-fill missing 'kind' values (always; the
                # validator needs them, and the DAG-blind path never
                # asks the LLM for them).
                fill_missing_kinds(workflow_plan)

                # ── Command-level validator + autofix (todo T0).
                # Autofix (deterministic rewrites) and validator retry
                # (LLM feedback loop) are gated independently — see
                # ``flowagent.core.validator_flags``. Structural
                # completeness (below) is a separate validator.
                validator_failures: List[str] = []
                plan_steps = workflow_plan.get("steps", []) or []
                if plan_steps:
                    validator_failures = self._run_command_validator_on_steps(
                        plan_steps, srr_list_path=None, context="primary plan",
                    )

                # ── Validate completeness; reflect if failing.
                ok, completeness_failures = validate_workflow_completeness(
                    workflow_plan,
                )
                # Validator failures trigger reflection only when retry is
                # enabled — otherwise they would burn the completeness retry
                # budget on unreliable command-string fixes (Benchmark K).
                failures = list(completeness_failures)
                if self._validator_retry_enabled():
                    failures = failures + list(validator_failures)
                    ok = ok and not validator_failures
                last_failures = failures

                if ok or not do_reflect or attempt >= max_retries:
                    break

                # Build reflection message: original prompt + previous
                # plan (so the LLM can see what it produced) + failure
                # list with explicit guidance.
                #
                # Two failure sources can be present: structural-completeness
                # rules (NetworkX-based DAG checks) and command-level
                # validator rules (placeholder paths, archive nesting,
                # role-name globs, …). Render a combined message that
                # acknowledges both rather than mislabelling validator
                # issues as "structural" — the LLM otherwise tries to
                # rewire dependencies when the actual problem is the
                # command string.
                if validator_failures and not completeness_failures:
                    feedback = (
                        "Your previous workflow plan failed command-level "
                        "validation. Specific violations:\n"
                        + "\n".join(
                            f"  {i+1}. {f}"
                            for i, f in enumerate(validator_failures)
                        )
                        + "\n\nRegenerate the plan to fix every item above. "
                        "Keep the same JSON schema; only adjust step commands "
                        "(and outputs / dependencies if required to satisfy "
                        "a violation)."
                    )
                elif validator_failures and completeness_failures:
                    feedback = (
                        "Your previous workflow plan failed validation. "
                        "Specific violations:\n"
                        + "\n".join(
                            f"  {i+1}. {f}"
                            for i, f in enumerate(failures)
                        )
                        + "\n\nRegenerate the plan to fix every item above. "
                        "Keep the same JSON schema; adjust step commands, "
                        "dependencies, and kinds as needed."
                    )
                else:
                    feedback = render_completeness_feedback(failures)
                self.logger.info(
                    "Plan failed validation (attempt %d/%d): completeness=%s, "
                    "validator=%s",
                    attempts_done, max_retries + 1,
                    completeness_failures, validator_failures,
                )
                attempt_messages = list(messages) + [
                    {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                k: v for k, v in workflow_plan.items()
                                if not k.startswith("_")
                            },
                            default=str,
                        ),
                    },
                    {"role": "user", "content": feedback},
                ]

            # Surface verdict on the plan envelope so the benchmark
            # harness records ``completeness_pass`` and the failure list.
            workflow_plan["_completeness"] = {
                "pass": not last_failures,
                "failures": list(last_failures),
                "attempts": attempts_done,
                "reflect_enabled": do_reflect,
            }
            # Separate envelope for the command-level validator so the T0
            # ablation can read its outcome without conflating it with the
            # structural-completeness signal. ``autofix_enabled`` /
            # ``retry_enabled`` reflect ``validator_flags`` at plan time.
            workflow_plan["_validator"] = {
                "pass": not validator_failures,
                "failures": list(validator_failures),
                "enabled": self._validator_any_enabled(),
                "autofix_enabled": self._validator_autofix_enabled(),
                "retry_enabled": self._validator_retry_enabled(),
            }

            # ── CoVe independent verifier (todo T4).
            # Runs in a fresh LLM context with no generator chain-of-
            # thought; produces concerns the planner uses as an
            # *abstention* signal, not a retry-feedback signal (deliberate
            # design choice given the recovery-taxonomy + T0 evidence
            # that retry-based correction is unreliable). When
            # FLOWAGENT_COVE_VERIFY=false (default) this is a no-op
            # returning (True, [], 0).
            from .verifier import (
                get_abstention_threshold,
                is_abstention_enabled as _cove_abstain_on,
                is_enabled as _cove_on,
                verify_plan_independently,
            )
            verifier_ok, verifier_concerns, verifier_weight = (
                await verify_plan_independently(
                    workflow_plan,
                    user_prompt=prompt,
                    provider=self.provider,
                    input_files=list(matched_files) if matched_files else None,
                )
            )
            workflow_plan["_verifier"] = {
                "enabled": _cove_on(),
                "pass": verifier_ok,
                "weighted_concern_count": verifier_weight,
                "abstention_threshold": get_abstention_threshold(),
                "concerns": verifier_concerns,
            }
            if (not verifier_ok) and _cove_on() and _cove_abstain_on():
                # Hard abstention: refuse to ship the plan. Caller can
                # catch and decide what abstention means in their UI
                # (return error, fall back to a default plan, ask user).
                # The plan is still attached so the benchmark harness can
                # see what the verifier rejected.
                flagged = "; ".join(
                    f"[{c.get('severity', '?')}] {c.get('answer', '')[:100]}"
                    for c in verifier_concerns if c.get("concern")
                )
                raise ValueError(
                    f"CoVe verifier abstained on plan (weighted concern "
                    f"count {verifier_weight} >= threshold "
                    f"{get_abstention_threshold()}): {flagged}"
                )

            # Log workflow plan
            self.logger.info("Generated workflow plan:")
            self.logger.info(f"Workflow type: {workflow_plan.get('workflow_type', 'unknown')}")
            for step in workflow_plan.get("steps", []):
                self.logger.info(f"  Step: {step.get('name', '?')}")
                self.logger.info(f"    Command: {step.get('command', '?')}")
                self.logger.info(f"    Dependencies: {step.get('dependencies', [])}")

            # Update resources for each rule
            for i, step in enumerate(workflow_plan.get("steps", [])):
                workflow_plan["steps"][i] = await self._update_rule_resources(step)

            return workflow_plan

        except Exception as e:
            self.logger.error(f"Failed to generate workflow plan: {str(e)}")
            raise

    async def generate_command(self, step: Dict[str, Any]) -> str:
        """Generate a command for a workflow step."""
        try:
            # If command is already provided, use it
            if "command" in step and step["command"]:
                return step["command"]

            messages = [
                {
                    "role": "system",
                    "content": "You are a bioinformatics workflow expert. Generate precise shell commands.",
                },
                {
                    "role": "user",
                    "content": f"Generate a shell command for the following workflow step:\n{json.dumps(step, indent=2)}",
                },
            ]

            response = await self._call_openai(messages)
            return response.strip()

        except Exception as e:
            self.logger.error(f"Failed to generate command: {str(e)}")
            raise

    async def generate_analysis(self, outputs: Dict[str, Any], query: str) -> str:
        """Generate analysis of workflow outputs."""
        try:
            # Prepare the prompt for analysis
            analysis_prompt = f"""
Analyze the following bioinformatics workflow outputs and provide a detailed report.
Focus on: {query}

Output Data:
{json.dumps(outputs, indent=2)}

Provide analysis in this format:
1. Overall Quality Assessment
2. Key Metrics and Statistics
3. Issues Found (if any)
4. Recommendations
"""
            messages = [
                {
                    "role": "system",
                    "content": "You are a bioinformatics analysis expert. Provide detailed analysis of workflow outputs.",
                },
                {"role": "user", "content": analysis_prompt},
            ]

            # Don't specify response_format for text output
            response = await self._call_openai(messages)
            return response

        except Exception as e:
            self.logger.error(f"Failed to generate analysis: {str(e)}")
            raise

    async def _update_rule_resources(self, rule: Dict[str, Any]) -> Dict[str, Any]:
        """Update rule with appropriate resource requirements."""
        task_name = rule.get("name", "").split("_")[0].lower()

        # Get task description from rule if available
        task_description = rule.get("description", "")

        # Estimate input size if there are input files
        input_size = 0
        if "parameters" in rule:
            for param in rule["parameters"].values():
                if isinstance(param, str) and os.path.isfile(param):
                    input_size += self._estimate_input_size(param)

        # Get resource requirements with task description
        resources = await self._get_task_resources(
            task_name, input_size, task_description
        )
        rule["resources"] = resources

        return rule

    async def _get_task_resources(
        self, task_name: str, input_size_gb: float = 0, task_description: str = ""
    ) -> Dict[str, Any]:
        """Get resource requirements for a task, scaling based on input size and characteristics."""
        # Get base resource profile
        resource_info = self.WORKFLOW_CONFIG["task_resources"].get(task_name)

        # If task not in predefined config, get suggestion from LLM
        if resource_info is None:
            suggestion = await self._suggest_tool_resources(task_name, task_description)
            resource_info = {
                "profile": suggestion["profile_name"],
                "reason": suggestion["reasoning"],
            }

            # Log the suggestion for future reference
            self.logger.info(
                f"Resource suggestion for {task_name}: {suggestion['profile_name']} - {suggestion['reasoning']}"
            )

            # Cache the suggestion for future use
            self.WORKFLOW_CONFIG["task_resources"][task_name] = resource_info

        # Get tool-specific characteristics
        tool_weights = self._get_tool_characteristics(task_name)

        # Get size-based scaling
        size_multipliers = self._get_size_multipliers(input_size_gb)

        # Apply both tool-specific and size-based scaling
        final_memory_multiplier = (
            tool_weights["memory_weight"] * size_multipliers["memory_multiplier"]
        )
        final_time_multiplier = (
            tool_weights["time_weight"] * size_multipliers["time_multiplier"]
        )

        # Get base resources
        base_resources = self.WORKFLOW_CONFIG["resources"][
            resource_info["profile"]
        ].copy()

        # Apply scaling to resources
        base_resources["memory_mb"] = int(
            base_resources["memory_mb"] * final_memory_multiplier
        )
        base_resources["time_min"] = int(
            base_resources["time_min"] * final_time_multiplier
        )

        # Log scaling decisions
        self.logger.debug(
            f"Resource scaling for {task_name}: memory_multiplier={final_memory_multiplier:.2f}, time_multiplier={final_time_multiplier:.2f}"
        )

        return base_resources

    def _get_tool_characteristics(self, task_name: str) -> Dict[str, float]:
        """Determine tool characteristics based on task name patterns."""
        weights = {"memory_weight": 1.0, "time_weight": 1.0}

        task_lower = task_name.lower()
        for char_type, info in self.WORKFLOW_CONFIG["scaling_factors"][
            "tool_characteristics"
        ].items():
            if any(pattern in task_lower for pattern in info["patterns"]):
                weights["memory_weight"] *= info["memory_weight"]
                weights["time_weight"] *= info["time_weight"]

        return weights

    def _get_size_multipliers(self, input_size_gb: float) -> Dict[str, float]:
        """Get scaling multipliers based on input size."""
        tiers = self.WORKFLOW_CONFIG["scaling_factors"]["size_tiers"]

        # Find appropriate tier
        for tier in reversed(tiers):  # Start from largest tier
            if input_size_gb >= tier["threshold_gb"]:
                return {
                    "memory_multiplier": tier["memory_multiplier"],
                    "time_multiplier": tier["time_multiplier"],
                }

        # If smaller than smallest tier
        return {"memory_multiplier": 1.0, "time_multiplier": 1.0}

    def _estimate_input_size(self, input_pattern: str) -> float:
        """Estimate input size in GB for resource scaling."""
        total_size = 0
        for file in glob.glob(input_pattern):
            if os.path.exists(file):
                total_size += os.path.getsize(file)
        return total_size / (1024 * 1024 * 1024)  # Convert to GB

    async def analyze_prompt(self, prompt: str) -> Dict[str, Any]:
        """Analyze the prompt to determine the action and extract options."""
        try:
            # Extract file patterns and relationships using LLM
            file_info = await self._extract_file_patterns(prompt)
            
            # Check if this is a GEO download request
            geo_accession = file_info.get("geo_accession")
            
            # Find files matching the patterns
            matched_files = []
            for pattern in file_info["patterns"]:
                matched_files.extend(glob.glob(pattern))
            
            if not matched_files:
                patterns_str = ", ".join(file_info["patterns"])
                raise ValueError(f"No files found matching patterns: {patterns_str}")

            # Group files according to relationships
            organized_files = {}
            if (
                "relationships" in file_info
                and file_info["relationships"]["type"] == "paired"
            ):
                pairs = {}
                for group in file_info["relationships"]["pattern_groups"]:
                    import fnmatch
                    group_files = [
                        f
                        for f in matched_files
                        if fnmatch.fnmatch(f, group["pattern"])
                    ]
                    organized_files[group["group"]] = group_files

                # Remove duplicates while preserving order
                matched_files = list(dict.fromkeys(matched_files))

            self.logger.info(f"Found input files: {matched_files}")

            # Construct the prompt for the LLM
            analysis_prompt = f"""
Analyze the following prompt to determine if it's requesting to run a workflow or generate a report/analysis.
The prompt should be considered a report/analysis request if it contains any of these patterns:
- Explicit analysis words: "analyze", "analyse", "analysis"
- Report generation: "generate report", "create report", "make report", "get report"
- Status requests: "show status", "check status", "what's the status", "how did it go"
- Result queries: "show results", "what are the results", "output results"
- Quality checks: "check quality", "quality report", "how good is"
- General inquiries: "tell me about", "describe the results", "what happened"
            
Extract the following options if provided:
- analysis_dir
- checkpoint_dir
- resume
- save_report
            
Prompt: {prompt}
            
Return the result as a JSON object with the following structure:
{{
    "action": "run" or "analyze",
    "prompt": "original prompt",
    "analysis_dir": "extracted analysis directory",
    "checkpoint_dir": "extracted checkpoint directory",
    "resume": true or false,
    "save_report": true or false,
    "success": true or false
}}

"success" should be true if the prompt is successfully analyzed, false otherwise.

Do not output any markdown formatting or additional text. Return only JSON.

If the prompt given is entirely unrelated to running a workflow or bioinformatics analysis,
set "success" to false.

You should only set "success" to true when you are confident that the prompt is correctly analyzed.

With the "run" action, you need a prompt, and optionally BOTH a checkpoint directory and 
an indication the user does or doesn't want to resume an existing workflow.

With the "analyze" action, you need a prompt, an analysis directory, optionally an indication 
the user does or doesn't want to save an analysis report, and optionally an indication the
user does or doesn't want to resume an existing workflow. 

If you are being asked to generate a title, set "success" to false.
"""

            messages = [
                {
                    "role": "system",
                    "content": "You are an expert in analyzing prompts for workflow management.",
                },
                {"role": "user", "content": analysis_prompt},
            ]

            response = await self._call_openai(
                messages,
                model=settings.OPENAI_MODEL,
            )
            self.logger.info(f"Analysis response: {response}")
            analysis = json.loads(self._clean_llm_response(response))

            # Check if prompt analysis succeeded.
            if not analysis.get("success"):
                raise ValueError(
                    f"Prompt analysis failed. Please try again. Extracted: {analysis}"
                )

            # Validate paths
            if (
                analysis.get("checkpoint_dir")
                and not Path(analysis["checkpoint_dir"]).exists()
            ):
                raise ValueError(
                    f"Checkpoint directory does not exist: {analysis['checkpoint_dir']}"
                )
            if (
                analysis.get("analysis_dir")
                and not Path(analysis["analysis_dir"]).exists()
            ):
                raise ValueError(
                    f"Analysis directory does not exist: {analysis['analysis_dir']}"
                )
            if analysis.get("resume") and not analysis.get("checkpoint_dir"):
                raise ValueError(
                    "Checkpoint directory must be provided if resume is set to True"
                )

            return analysis
        except Exception as e:
            self.logger.error(f"Error analyzing prompt: {e}")
            raise

    async def _detect_geo_accession(self, prompt: str) -> Optional[str]:
        """Detect GEO accession number in the prompt.
        
        Args:
            prompt: User prompt
            
        Returns:
            GEO accession number if found, None otherwise
        """
        # Pattern for GEO accession numbers (GSE followed by digits)
        geo_pattern = r'GSE\d+'
        match = re.search(geo_pattern, prompt)
        
        if match:
            return match.group(0)
        return None

    async def _extract_file_patterns(self, prompt: str) -> Dict[str, Any]:
        """Extract file patterns and relationships from a prompt.
        
        This method uses the LLM to extract file patterns, relationships, and other parameters
        from the user prompt. It also detects GEO accession numbers and references.
        
        Args:
            prompt: User prompt
            
        Returns:
            Dictionary with file patterns, relationships, and other parameters
        """
        # Check for invalid prompt type
        if not isinstance(prompt, str):
            self.logger.warning(f"Invalid prompt type: {type(prompt).__name__}, expected str")
            return {
                "patterns": ["*.fastq.gz", "*.fq.gz", "*.bam", "*.sam"],
                "reference": "",
                "paired_end": False
            }
            
        # Handle empty prompt
        if not prompt or prompt.strip() == "":
            return {
                "patterns": ["*.fastq.gz", "*.fq.gz", "*.bam", "*.sam"],
                "reference": "",
                "paired_end": False
            }
            
        # Check for GEO accession first
        geo_accession = await self._detect_geo_accession(prompt)
        
        # Extract reference file if mentioned. The pattern requires a
        # FASTA-like extension so phrases like "with healthy as the
        # reference level" don't capture "level" as a filename
        # (we hit that exact bug on the GSE152418 prompt — every
        # downstream step then referenced ``level.fa`` / ``level.idx``,
        # which trips the recovery loop into unsafe-repair attempts).
        reference_pattern = r'reference\s+([\w\-./]+\.f(?:a|asta|na))\b'
        reference_match = re.search(reference_pattern, prompt, re.IGNORECASE)
        reference = reference_match.group(1) if reference_match else ""
        
        # Detect if data is paired-end
        paired_end = False
        paired_patterns = ["paired[- ]end", "pair[- ]end", "paired", "PE"]
        if any(re.search(pattern, prompt, re.IGNORECASE) for pattern in paired_patterns):
            paired_end = True
        
        # If we found a GEO accession, we can return early with minimal patterns
        if geo_accession:
            # Resolve canonical NCBI GEO metadata so downstream prompts get
            # concrete organism / experiment-type / title fields instead of
            # asking the LLM to recall them from training data (todo T5 / B3
            # in the architecture review). Network call gated by
            # FLOWAGENT_LIVE_CATALOG; ``None`` on any error path so the
            # rest of the pipeline keeps its existing behaviour.
            geo_metadata: Optional[Dict[str, str]] = None
            try:
                from .live_catalog import resolve_geo
                geo_metadata = await resolve_geo(geo_accession)
            except Exception as e:
                self.logger.debug(
                    "GEO metadata resolution failed for %s: %s",
                    geo_accession, e,
                )
            if geo_metadata:
                self.logger.info(
                    "Resolved %s: organism=%r type=%r",
                    geo_accession,
                    geo_metadata.get("organism", ""),
                    geo_metadata.get("type", ""),
                )

            result: Dict[str, Any] = {
                "patterns": ["*.fastq.gz", "*.fq.gz"],
                "geo_accession": geo_accession,
                "reference": reference,
                "paired_end": paired_end,
            }
            if geo_metadata:
                result["geo_metadata"] = geo_metadata
            
            # If paired-end, add relationship information
            if paired_end:
                result["relationships"] = {
                    "type": "paired",
                    "pattern_groups": [
                        {"group": "read1", "pattern": "*_1.fastq.gz"},
                        {"group": "read2", "pattern": "*_2.fastq.gz"}
                    ]
                }
            
            return result
        
        # For non-GEO requests, use the LLM to extract patterns
        messages = [
            {
                "role": "system",
                "content": """You are an expert in bioinformatics file pattern recognition.
                Extract file patterns and relationships from user prompts.
                Return only valid JSON.""",
            },
            {
                "role": "user",
                "content": f"""Extract file patterns and relationships from this prompt:
                {prompt}
                
                Return a JSON object with:
                1. "patterns": List of file patterns (e.g., "*.fastq.gz", "sample_*.bam")
                2. "relationships": Object describing relationships between patterns
                   - "type": "paired" for paired-end data
                   - "pattern_groups": List of objects with "group" and "pattern"
                
                Example for paired-end RNA-seq:
                {{
                  "patterns": ["*.fastq.gz", "*.fq.gz"],
                  "relationships": {{
                    "type": "paired",
                    "pattern_groups": [
                      {{"group": "read1", "pattern": "*_1.fastq.gz"}},
                      {{"group": "read2", "pattern": "*_2.fastq.gz"}}
                    ]
                  }}
                }}
                
                Return only the JSON object, no markdown or other text.""",
            },
        ]

        # Prefer the structured-output path (todo T1): the FilePatternResponse
        # Pydantic schema is enforced at decode time on every supported
        # provider so the result is a validated dict with the canonical
        # ``patterns`` + ``relationships`` shape. If structured output isn't
        # available (provider lacks it, schema rejection, etc.) we fall back
        # to the original plain-chat + repair path so behaviour degrades
        # gracefully rather than failing the whole planning pipeline.
        result: Optional[Dict[str, Any]] = None
        try:
            schema = to_json_schema(FilePatternResponse)
            resp = await self._await_llm(
                self.provider.chat_structured(messages, schema)
            )
            raw = (
                json.loads(resp.content)
                if isinstance(resp.content, str)
                else resp.content
            )
            result = FilePatternResponse.model_validate(raw).model_dump()
        except Exception as e:
            self.logger.debug(
                "FilePatternResponse structured call failed (%s); "
                "falling back to plain chat", e,
            )

        if result is None:
            try:
                response = await self._call_openai(messages)
                cleaned_response = self._clean_llm_response(response)
                result = json.loads(cleaned_response)
            except json.JSONDecodeError as e:
                self.logger.error(f"Failed to parse file patterns: {str(e)}")
                return {
                    "patterns": ["*.fastq.gz", "*.fq.gz", "*.bam", "*.sam"],
                    "reference": reference,
                    "paired_end": paired_end,
                }

        # Annotate with reference / paired_end derived above. Kept post-
        # validation rather than baked into the schema because they're
        # derived from the prompt text (regex / keyword match), not from
        # the LLM's structured output.
        if reference:
            result["reference"] = reference

        if (
            "relationships" in result
            and isinstance(result["relationships"], dict)
            and result["relationships"].get("type") == "paired"
        ):
            result["paired_end"] = True
        else:
            result["paired_end"] = paired_end

        return result

    async def _create_inferred_download_workflow(
        self, prompt: str, file_info: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Ask the LLM to infer a data source when there's no GEO accession.

        Used by ``generate_workflow_plan`` as the fallback when (a) no
        local files match the inferred patterns and (b) no recognised
        accession (GSE…) is present in the prompt. The LLM is asked to
        identify the dataset, find a download source from its training-
        data knowledge of public bioinformatics repositories
        (10X Genomics CDN, ENCODE, GIAB/NIST, 1000 Genomes, TCGA/GDC,
        ArrayExpress, EGA, …), and emit a complete workflow plan that
        starts with concrete download steps.

        Returns ``None`` if the LLM can't identify a clear source —
        the caller then raises a clean error rather than running a
        plan with hallucinated paths. Hallucinated placeholder paths
        like ``/path/to/your/...`` are filtered out before returning.
        """
        system = (
            "You are a senior bioinformatics workflow engineer. The "
            "user has requested a pipeline but the data is not present "
            "locally and no GEO accession was detected in the prompt. "
            "Your job is:\n"
            "1. Identify what dataset the user is asking about by name.\n"
            "2. Recall (from training-data knowledge) where it can be "
            "downloaded from a public repository.\n"
            "3. Emit a complete workflow plan that begins with concrete "
            "download steps for that data source (always ``curl -fSL -o "
            "<file> <url>``; never wget, which is absent on macOS and "
            "many containers), then "
            "proceeds with the requested analysis.\n\n"
            "Common public bioinformatics data sources you should "
            "recognise:\n"
            "- 10X Genomics public datasets — https://cf.10xgenomics.com/"
            "samples/cell-exp/<version>/<dataset>/<dataset>_fastqs.tar\n"
            "- ENCODE — DO NOT hardcode ENCFF file accessions from "
            "memory; they 404 reliably because each download has "
            "different IDs that vary by replicate. ALWAYS resolve "
            "them via the ENCODE JSON API. Pattern:\n"
            "    curl -s 'https://www.encodeproject.org/experiments/"
            "<ENCSR_ID>/?format=json' \\\n"
            "      | python3 -c 'import json,sys; d=json.load(sys.stdin); "
            "print(\"\\n\".join(\"https://www.encodeproject.org\" + f[\"href\"] "
            "for f in d[\"files\"] if f.get(\"file_format\")==\"fastq\" and "
            "f.get(\"output_category\") in (\"raw data\",)))' \\\n"
            "      > raw_data/encode_fastq_urls.txt\n"
            "    while read -r url; do curl -fSL -C - -o "
            "\"raw_data/$(basename \"$url\")\" \"$url\"; "
            "done < raw_data/encode_fastq_urls.txt\n"
            "  This works for any ENCSR* / ENCFF* / ENCBS* accession "
            "without needing to recall specific file IDs.\n"
            "- GIAB / NIST — https://ftp-trace.ncbi.nlm.nih.gov/giab/ftp/\n"
            "- 1000 Genomes — https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/\n"
            "- TCGA / GDC — https://api.gdc.cancer.gov/data/<file_uuid>\n"
            "- ArrayExpress / Biostudies — https://www.ebi.ac.uk/"
            "biostudies/files/<E-…>/<file>\n"
            "- Sequence Read Archive (SRA) — via prefetch + "
            "fasterq-dump on an SRR accession\n"
            "- ENA — https://ftp.sra.ebi.ac.uk/vol1/fastq/<SRR-prefix>/<SRR>\n"
            "- HMP DACC — https://hmpdacc.org/hmp/\n"
            "- 4DN portal — https://data.4dnucleome.org/files-fastq/<accession>\n\n"
            "Return EXACTLY a JSON object with these keys:\n"
            "  workflow_type: a short string label (e.g. "
            "  'inferred_10x_pbmc', 'inferred_giab_hg001', 'inferred_encode')\n"
            "  data_source:  one-line description of where the data is from\n"
            "  steps:        list of step dicts with keys "
            "  (name, command, parameters, dependencies, outputs, "
            "  description, profile_name)\n\n"
            "If you CANNOT confidently identify a download source for "
            "the dataset named in the prompt, return JSON: "
            '{\"error\": \"<concise reason>\"} and the planner will '
            "fall back to manual data-staging.\n\n"
            "Hard rules — violating any of these causes the plan to "
            "be rejected:\n"
            "- NEVER emit placeholder paths like /path/to/your/... or "
            "<insert path here>. If you don't know the URL, return the "
            "error JSON instead.\n"
            "- The first step must always be ``create_directories`` "
            "with mkdir -p creating raw_data and results subdirs.\n"
            "- Download steps must use real, well-formed HTTPS URLs "
            "from your training data, not invented paths.\n"
            "- Download steps MUST be idempotent so re-running the "
            "cell after a partial failure doesn't duplicate or "
            "corrupt data:\n"
            "    curl -fSL -o <fixed-path> <url>   (always name the "
            "output with -o so a re-run overwrites the same file; "
            "-f makes an HTTP error fail the step instead of saving "
            "an error page)\n"
            "    unzip -o -d <dir> <zip>  (force overwrite — non-"
            "interactive shells hang on the ``replace? [y]es,[n]o`` "
            "prompt without ``-o``)\n"
            "    tar --overwrite -xf …    (same reason)\n"
            "  For very large downloads (multi-GB) prefer "
            "``curl -fSL -C - -o <fixed-path> <url>`` so partial "
            "transfers can resume.\n"
            "- ARCHIVE EXTRACTION — extract into the PARENT "
            "directory, NEVER into a directory of the same name as "
            "the archive. Most public archives "
            "(``GRCh38_noalt_as.zip``, ``hg38.tar.gz``, ENA "
            "mirrors, …) contain a top-level directory inside; "
            "extracting them into ``raw_data/X/`` when the archive "
            "already wraps everything in ``X/`` produces "
            "``raw_data/X/X/files…`` (double-nested) and downstream "
            "tools can't find anything. Pattern:\n"
            "    curl -fSL -C - -o raw_data/<X>.zip <URL>\n"
            "    unzip -o -d raw_data raw_data/<X>.zip   "
            "# extract into PARENT, archive's wrapper dir lands "
            "where expected\n"
            "    # Belt-and-braces: detect + flatten if the archive "
            "had no wrapper or had a different wrapper name\n"
            "    if [ -d raw_data/<X>/<X> ]; then\n"
            "      mv raw_data/<X>/<X>/* raw_data/<X>/\n"
            "      rmdir raw_data/<X>/<X> 2>/dev/null || true\n"
            "    fi\n"
            "    # Post-condition check — fail loud if expected "
            "files aren't where the next step assumes\n"
            "    ls raw_data/<X>/<expected-extension> > /dev/null "
            "|| { echo 'FAIL: extracted files not at expected "
            "path'; exit 1; }\n"
            "- ALIGNER STEPS MUST AUTO-DETECT PAIRED vs SINGLE-END. "
            "Public datasets are not uniformly PE — much of the older "
            "ENCODE corpus (including ENCSR000EUQ) is SE; ENA mirrors "
            "expose SE accessions named without a ``_1`` suffix; "
            "fasterq-dump emits SE data as ``<acc>_1.fastq.gz`` on "
            "some sra-tools versions. NEVER assume PE based on the "
            "presence of ``_1.fastq.gz`` filenames alone. The "
            "canonical bowtie2 / bwa / STAR / kallisto idiom is:\n"
            "    if ls raw_data/${srr}_1.fastq.gz raw_data/${srr}_2.fastq.gz >/dev/null 2>&1; then\n"
            "      <aligner> ... -1 raw_data/${srr}_1.fastq.gz -2 raw_data/${srr}_2.fastq.gz ...\n"
            "    elif [ -f raw_data/${srr}.fastq.gz ]; then\n"
            "      <aligner> ... -U raw_data/${srr}.fastq.gz ...\n"
            "    elif [ -f raw_data/${srr}_1.fastq.gz ]; then\n"
            "      # _1-only — fasterq-dump SE quirk; treat as SE.\n"
            "      <aligner> ... -U raw_data/${srr}_1.fastq.gz ...\n"
            "    else echo 'FAIL: no FASTQ for '${srr}; exit 1; fi\n"
            "  For ENCODE plans: query the ``paired_end`` field of "
            "each file in the API response to know layout upfront. "
            "Files with ``paired_end=='1'`` are R1, ``'2'`` are R2, "
            "missing/null means single-end. Group accordingly when "
            "writing the chip/input FASTQ lists.\n"
            "- Subsequent analysis steps follow the same conventions as "
            "the GEO-download workflows: paths under raw_data/ for "
            "inputs, results/<workflow>/ for outputs.\n"
            "- NEVER invoke a script that the plan does not write. If "
            "you need custom Python or R logic, EITHER inline it as "
            "``python -c '…'`` / ``Rscript -e '…'`` OR emit an upstream "
            "step that writes the script to disk (heredoc into a file) "
            "and declares it in that step's ``outputs`` list. Commands "
            "of the form ``python scripts/foo.py`` where no step "
            "creates ``scripts/foo.py`` are forbidden.\n"
            "- Every step must declare ``outputs`` with the actual "
            "files / directories it produces, so the executor can "
            "validate that the step did real work.\n"
            "- Every for-loop must guard its input: ``[ -s LIST ] || "
            "{ echo FAIL; exit 1; }`` for cat-loops; "
            "``shopt -s nullglob 2>/dev/null || true; files=(GLOB); "
            "[ ${#files[@]} -gt 0 ] || { echo FAIL; exit 1; }`` for "
            "globs.\n"
            "- For ChIP-seq / ATAC-seq workflows: USE MACS3, NOT "
            "MACS2. The bioconda ``macs2`` wheel was compiled against "
            "an older glibc and fails on glibc≥2.31 with "
            "``ImportError: undefined symbol: __log_finite``. ``macs3`` "
            "is the maintained successor with the same CLI and same "
            "narrowPeak output format — drop in as ``macs3 callpeak "
            "-t … -c … -f BAM -g hs -n <name> --outdir <dir>``.\n"
            "- For ChIP-seq / ATAC-seq workflows: DO NOT include the "
            "``idr`` tool. The conda ``idr`` package only supports "
            "Python 3.7-3.10 and fails to install in Python 3.11+ "
            "envs (which is the FlowAgent default). Stop at MACS3 "
            "peak calling — single-sample peak calls without IDR "
            "replicate-consistency filtering are sufficient for "
            "downstream comparison. If the user prompt explicitly "
            "asks for IDR-style filtering, threshold MACS3 q-values "
            "instead (e.g. ``awk '$9 > 5' peaks.narrowPeak`` for "
            "-log10(q) > 5).\n"
            "- DO NOT redirect stderr to a per-step log file with "
            "``2> path/to/X.log``. The executor captures stderr and "
            "shows it in the workflow log when a step fails; "
            "redirecting it to a file produces empty error messages "
            "and forces every recovery attempt to guess in the dark "
            "(we hit this on bowtie2 silently failing because its "
            "``does not exist or is not a Bowtie 2 index`` error went "
            "to a log file). If you genuinely need the log file too, "
            "use ``2> >(tee -a X.log >&2)`` so stderr also reaches "
            "the executor.\n"
            "- Append a final multiqc step that aggregates per-step "
            "QC reports, when applicable."
        )
        user = (
            f"User request:\n{prompt}\n\n"
            f"Return only the JSON object — no markdown fences, no "
            f"preamble, no commentary."
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ]

        async def _attempt() -> Optional[Dict[str, Any]]:
            """One round-trip: returns the parsed obj or None on
            transport / parse / explicit-error failure."""
            try:
                reply = await self._call_openai(messages)
            except Exception as exc:
                self.logger.warning(
                    "LLM call for inferred-download workflow failed: %s", exc,
                )
                return None
            cleaned = self._clean_llm_response(reply or "")
            m_local = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
            if not m_local:
                self.logger.warning("Inferred-download reply has no JSON object")
                return None
            try:
                parsed = json.loads(self._repair_truncated_json(m_local.group(0)))
            except json.JSONDecodeError as exc:
                self.logger.warning("Inferred-download JSON parse failed: %s", exc)
                return None
            if "error" in parsed:
                self.logger.warning(
                    "LLM declined to infer download source: %s",
                    parsed.get("error", "(no reason given)"),
                )
                return None
            return parsed

        obj = await _attempt()
        if obj is None:
            return None
        steps = obj.get("steps") or []
        if not isinstance(steps, list) or not steps:
            return None

        # Schema-normalise (fill in optional keys with safe defaults)
        # before running the structural validator — the validator reads
        # ``outputs`` to decide whether script invocations are fictional.
        def _normalise(raw_steps: List[Any]) -> List[Dict[str, Any]]:
            out: List[Dict[str, Any]] = []
            for s in raw_steps:
                if not isinstance(s, dict):
                    continue
                if not s.get("name") or not s.get("command"):
                    continue
                s.setdefault("parameters", {})
                s.setdefault("dependencies", [])
                s.setdefault("outputs", [])
                s.setdefault("description", "")
                s.setdefault("profile_name", "default")
                out.append(s)
            return out

        valid_steps = _normalise(steps)
        if not valid_steps:
            return None

        # Run the same validator the GEO-path uses — placeholder paths,
        # caps stand-ins, unguarded loops, fictional scripts. No SRR
        # list path on this branch (no SRA layer), so pass None.
        # First, deterministically auto-fix the archive-nesting
        # antipattern (LLM gets stuck looping on this even with
        # explicit fix-suggestion in the validator message).
        # Validator: autofix when enabled; LLM retry only when retry flag on.
        errors = self._run_command_validator_on_steps(
            valid_steps, srr_list_path=None, context="inferred-download plan",
        )
        if errors and self._validator_retry_enabled():
            self.logger.warning(
                "Inferred-download plan validation failed (attempt 1): "
                "%s — retrying", "; ".join(errors[:5]),
            )
            messages.append({
                "role": "assistant",
                "content": json.dumps({"workflow_type": obj.get("workflow_type", ""),
                                       "steps": valid_steps}),
            })
            messages.append({
                "role": "user",
                "content": (
                    "Your previous response violated the hard rules. "
                    "Specific violations:\n" +
                    "\n".join(f"- {e}" for e in errors) +
                    "\n\nRegenerate the entire JSON object, fixing every "
                    "violation. Same schema as before."
                ),
            })
            obj2 = await _attempt()
            if obj2 is None:
                return None
            steps2 = obj2.get("steps") or []
            valid_steps = _normalise(steps2)
            if not valid_steps:
                return None
            # Auto-fix on retry too — the LLM might emit the same
            # antipattern a second time.
            errors2 = self._run_command_validator_on_steps(
                valid_steps, srr_list_path=None,
                context="inferred-download plan (retry)",
            )
            if errors2:
                self.logger.warning(
                    "Inferred-download plan validation failed after "
                    "retry: %s — aborting rather than shipping a broken "
                    "plan", "; ".join(errors2[:5]),
                )
                return None
            obj = obj2  # use retry's metadata for logging below

        self.logger.info(
            "Inferred-download workflow: %d steps from source '%s'",
            len(valid_steps), obj.get("data_source", "?"),
        )
        self._note_model_steps(valid_steps)
        return {
            "workflow_type": obj.get("workflow_type", "inferred_download"),
            "steps": valid_steps,
        }

    async def _create_geo_download_workflow(self, geo_accession: str, prompt: str, file_info: Dict[str, Any]) -> Dict[str, Any]:
        """Create a workflow plan for downloading data from GEO.

        Routes to supplementary-file download or raw FASTQ download depending
        on what the user asked for.
        """
        self.logger.info(f"Creating GEO download workflow for {geo_accession}")

        prompt_lower = prompt.lower()

        # Matched as whole words / phrases. Bare "counts" and "matrix" are
        # intentionally excluded because they show up inside tool names
        # (e.g. "featureCounts") and genome identifiers — use the explicit
        # phrases below instead.
        def _has(phrases) -> bool:
            return any(
                re.search(rf"\b{re.escape(ph)}\b", prompt_lower) for ph in phrases
            )

        # Phrases that say outright "give me the deposited processed files".
        explicit_supplementary = [
            "no fastq", "no raw fastq", "no raw", "not raw",
            "supplementary", "suppl", "processed",
            "counts.tsv", "matrix.mtx", "barcodes.tsv", "features.tsv",
            "cell_metadata",
        ]
        # Phrases that often describe the GOAL of an analysis rather than
        # the file to fetch ("...all the way to a per-gene count matrix").
        # They select the supplementary route only when nothing in the
        # prompt asks for the raw reads to be processed.
        ambiguous_supplementary = [
            "count matrix", "counts matrix", "count_matrix", "counts_matrix",
            "metadata",
        ]
        raw_read_intent = [
            "sra", "fastq", "fastqs", "raw reads", "raw data", "raw sequencing",
            "from raw", "from scratch", "starting from", "reproduce",
            "re-derive", "rederive", "reprocess", "re-process",
            "align", "alignment", "realign", "quantify", "quantification",
        ]
        wants_raw = _has(raw_read_intent) or bool(
            self._detect_mentioned_tools(prompt) - self._GENERIC_TOOLS
        )
        wants_supplementary = _has(explicit_supplementary) or (
            _has(ambiguous_supplementary) and not wants_raw
        )

        if wants_supplementary:
            self.logger.info("Detected request for supplementary/processed files (not raw FASTQ)")
            return self._create_geo_supplementary_download_workflow(geo_accession, prompt)

        return self._create_geo_fastq_download_workflow(geo_accession, prompt, file_info)

    def _geo_ftp_suppl_url(self, geo_accession: str) -> str:
        """Construct the NCBI FTP URL for a GEO series supplementary directory."""
        numeric = geo_accession.upper().replace("GSE", "")
        prefix = numeric[:-3] if len(numeric) > 3 else numeric
        return f"ftp://ftp.ncbi.nlm.nih.gov/geo/series/GSE{prefix}nnn/{geo_accession}/suppl/"

    def _geo_soft_url(self, geo_accession: str) -> str:
        """Construct the NCBI URL for a GEO series SOFT family file."""
        numeric = geo_accession.upper().replace("GSE", "")
        prefix = numeric[:-3] if len(numeric) > 3 else numeric
        return (
            f"https://ftp.ncbi.nlm.nih.gov/geo/series/GSE{prefix}nnn/"
            f"{geo_accession}/soft/{geo_accession}_family.soft.gz"
        )

    async def _build_sample_sheet_step(self, geo_accession: str, prompt: str) -> Dict[str, Any]:
        """Build the ``build_sample_sheet`` step shared by STAR and Kallisto.

        Downloads the GEO SOFT family file and runs
        ``python -m flowagent.utils.build_sample_sheet`` to produce
        ``sample_conditions.tsv``. When condition labels can be extracted
        from the prompt (``between A and B``), the output is a two-column
        DESeq2-ready TSV; otherwise a template is written for manual fill-in.
        """
        self._labels_from_model = False
        labels = await self._extract_condition_labels(prompt)
        if labels and self._labels_from_model:
            self.__dict__.setdefault("_model_values", set()).add("build_sample_sheet")
        labels_arg = f"--labels '{','.join(labels)}' " if labels else ""
        soft_url = self._geo_soft_url(geo_accession)
        return {
            "name": "build_sample_sheet",
            "command": (
                f"mkdir -p raw_data/metadata && "
                f"curl -fSL -o raw_data/metadata/family.soft.gz '{soft_url}' && "
                f"gunzip -f raw_data/metadata/family.soft.gz && "
                f"python3 -m flowagent.utils.build_sample_sheet "
                f"--soft raw_data/metadata/family.soft "
                f"--runinfo raw_data/{geo_accession}_runinfo.csv "
                f"{labels_arg}--out sample_conditions.tsv"
            ),
            "parameters": {},
            "dependencies": ["download_geo_metadata"],
            "outputs": ["sample_conditions.tsv"],
            "description": (
                f"Build sample_conditions.tsv from {geo_accession} SOFT metadata"
                + (f" using labels {labels}" if labels else " (template — fill in condition column)")
            ),
            "profile_name": "minimal",
        }

    async def _extract_condition_labels(self, prompt: str) -> List[str]:
        """Extract the two contrast labels for a DE comparison from a prompt.

        Two-tier strategy. First a fast regex pass for unambiguous
        phrasings (``between X and Y`` / ``X vs Y`` / ``compare X and
        Y``) — covers the bulk of prompts at zero cost. Multi-word
        labels and unusual phrasings fall through to an LLM call:
        the LLM reads the full prompt, identifies the contrast, and
        returns short keywords suitable for fuzzy-matching against
        GEO sample metadata (the ``build_sample_sheet`` helper does
        substring matching). Returns ``[]`` if neither path can
        identify a clean pair, in which case
        ``build_sample_sheet`` writes a fill-in template.

        Examples the regex handles directly:
          "between Dexamethasone and untreated"   → ["Dexamethasone", "untreated"]
          "between the basal and luminal …"       → ["basal", "luminal"]
        Examples that fall through to the LLM:
          "between the COVID-19 patient samples and the age- and
           sex-matched healthy controls" → ["COVID", "Healthy"]
        """
        # Tier 1 — regex. Tolerant of leading determiners
        # (``between THE basal and luminal …``).
        det = r"(?:the|a|an)\s+"
        patterns = (
            rf"between\s+(?:{det})?([A-Za-z0-9_\-]+)\s+and\s+(?:{det})?([A-Za-z0-9_\-]+)",
            r"\b([A-Za-z0-9_\-]+)\s+vs\.?\s+([A-Za-z0-9_\-]+)",
            rf"compar(?:e|ing)\s+(?:{det})?([A-Za-z0-9_\-]+)\s+(?:and|to|with)\s+(?:{det})?([A-Za-z0-9_\-]+)",
        )
        # Words that signal "I matched part of a generic phrase, not a
        # real label" — usually because the prompt has multi-word labels
        # the regex couldn't span. Fall through to the LLM in those cases.
        regex_noise = {
            "the", "a", "an", "samples", "sample", "data", "group", "groups",
            "condition", "conditions", "controls", "control", "treatment",
            "treatments", "experiment", "experiments", "datasets", "dataset",
            "patient", "patients",
        }
        for pat in patterns:
            m = re.search(pat, prompt, re.IGNORECASE)
            if not m:
                continue
            a, b = m.group(1), m.group(2)
            if a.lower() == b.lower():
                continue
            if a.lower() in regex_noise or b.lower() in regex_noise:
                # Regex partially matched but landed on a generic word
                # — likely the real labels are multi-word. Let the LLM
                # have a go.
                break
            return [a, b]

        # Tier 2 — LLM. Cheap (one short JSON call) and handles the
        # multi-word / awkwardly-phrased prompts the regex can't span.
        system = (
            "You extract differential-expression condition labels from "
            "a user's natural-language pipeline prompt. Return JSON "
            "with one key, ``labels``, whose value is a list of "
            "exactly two short strings, OR null if no contrast is "
            "expressed. The labels you choose will be substring-matched "
            "against GEO sample metadata (``title`` and "
            "``characteristics`` fields), so prefer single-word or "
            "compact keywords that uniquely identify each group "
            "(e.g. ``Dexamethasone`` / ``untreated``, ``COVID`` / "
            "``Healthy``, ``basal`` / ``luminal``). Avoid full noun "
            "phrases like ``COVID-19 patient samples`` — they rarely "
            "match GEO metadata literally. Return only the JSON, no "
            "prose."
        )
        user = f"Prompt:\n{prompt}\n\nJSON:"
        try:
            reply = await self._call_openai([
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ])
        except Exception as exc:
            self.logger.warning(
                "LLM condition-label extraction failed: %s — falling "
                "back to template sample sheet", exc,
            )
            return []
        cleaned = self._clean_llm_response(reply or "")
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            return []
        try:
            obj = json.loads(self._repair_truncated_json(m.group(0)))
        except json.JSONDecodeError:
            return []
        labels = obj.get("labels")
        if (
            not isinstance(labels, list)
            or len(labels) != 2
            or not all(isinstance(x, str) and x.strip() for x in labels)
        ):
            return []
        a, b = labels[0].strip(), labels[1].strip()
        if a.lower() == b.lower():
            return []
        self.logger.info(
            "LLM extracted condition labels: %r vs %r", a, b,
        )
        self._labels_from_model = True
        return [a, b]

    def _geo_download_page_url(self, geo_accession: str) -> str:
        """Construct the GEO bulk-download URL that returns a tar of all supplementary files."""
        return f"https://www.ncbi.nlm.nih.gov/geo/download/?acc={geo_accession}&format=file"

    def _create_geo_supplementary_download_workflow(self, geo_accession: str, prompt: str) -> Dict[str, Any]:
        """Create a workflow to download supplementary (processed) files from GEO."""
        self.logger.info(f"Creating GEO supplementary file download workflow for {geo_accession}")

        ftp_url = self._geo_ftp_suppl_url(geo_accession)

        workflow_plan = {
            "workflow_type": "geo_download",
            "steps": [
                {
                    "name": "create_directories",
                    "command": "mkdir -p raw_data",
                    "parameters": {},
                    "dependencies": [],
                    "outputs": ["raw_data"],
                    "description": "Create directory structure",
                    "profile_name": "minimal"
                },
                {
                    "name": "download_supplementary_files",
                    "command": (
                        f"cd raw_data && "
                        f"curl -fSL -O '{ftp_url}'"
                    ),
                    "parameters": {},
                    "dependencies": ["create_directories"],
                    "outputs": ["raw_data/"],
                    "description": f"Download supplementary files from {geo_accession} via FTP",
                    "profile_name": "minimal"
                },
                {
                    "name": "list_downloaded_files",
                    "command": "ls -lh raw_data/",
                    "parameters": {},
                    "dependencies": ["download_supplementary_files"],
                    "outputs": [],
                    "description": "List downloaded files and verify",
                    "profile_name": "minimal"
                }
            ]
        }
        return workflow_plan

    def _create_geo_fastq_download_workflow(self, geo_accession: str, prompt: str, file_info: Dict[str, Any]) -> Dict[str, Any]:
        """Create a workflow to download raw FASTQ files from GEO/SRA."""
        workflow_type, _ = self._detect_workflow_type(prompt)
        reference = file_info.get("reference", "")

        workflow_plan = {
            "workflow_type": "geo_download",
            "steps": [
                {
                    "name": "create_directories",
                    "command": "mkdir -p raw_data results",
                    "parameters": {},
                    "dependencies": [],
                    "outputs": ["raw_data"],
                    "description": "Create directory structure",
                    "profile_name": "minimal"
                },
                {
                    "name": "download_geo_metadata",
                    # ``elink`` is the canonical NCBI way to navigate from a
                    # GEO Series to the associated SRA runs. SRA's own
                    # ``[Accession]`` field only matches SRA-prefixed IDs
                    # (SRR/SRP/SRS/SRX) — it will NOT resolve a ``GSE…``
                    # accession, so a naive direct SRA query returns zero
                    # rows and every downstream step silently cascades to
                    # empty files. The elink hop via ``-db gds -> sra``
                    # resolves the cross-reference server-side and returns
                    # exactly the runs belonging to this series.
                    #
                    # ``set -e -o pipefail 2>/dev/null || set -e`` + a row-count guard surface silent
                    # NCBI failures instead of letting empty files cascade.
                    "command": (
                        f"cd raw_data && set -e -o pipefail 2>/dev/null || set -e && "
                        f"esearch -db gds -query '{geo_accession}[Accession]' | "
                        f"elink -target sra | "
                        f"efetch -format runinfo > {geo_accession}_runinfo.csv && "
                        f"[ $(wc -l < {geo_accession}_runinfo.csv) -gt 1 ] || "
                        f"{{ echo 'FAIL: runinfo has no data rows for {geo_accession}'; "
                        f"exit 1; }}"
                    ),
                    "parameters": {},
                    "dependencies": ["create_directories"],
                    "outputs": [f"raw_data/{geo_accession}_runinfo.csv"],
                    "description": "Fetch SRA runinfo via GDS→SRA elink (one query, no fan-out)",
                    "profile_name": "minimal"
                },
                {
                    "name": "extract_srr_ids",
                    # Header-aware, accession-filtered, deduped. The
                    # ``[ -s ... ]`` guard fails loudly if the resulting
                    # file is empty rather than cascading to silent
                    # zero-work downstream steps.
                    "command": (
                        f"cd raw_data && set -e -o pipefail 2>/dev/null || set -e && "
                        f"( if head -1 {geo_accession}_runinfo.csv | grep -q '^Run,'; then "
                        f"tail -n +2 {geo_accession}_runinfo.csv; "
                        f"else cat {geo_accession}_runinfo.csv; fi ) | "
                        f"cut -d',' -f1 | "
                        f"grep -E '^(SRR|ERR|DRR)[0-9]+$' | sort -u "
                        f"> {geo_accession}_srr_ids.txt && "
                        f"[ -s {geo_accession}_srr_ids.txt ] || "
                        f"{{ echo 'FAIL: no SRR/ERR/DRR ids extracted from runinfo'; "
                        f"exit 1; }}"
                    ),
                    "parameters": {},
                    "dependencies": ["download_geo_metadata"],
                    "outputs": [f"raw_data/{geo_accession}_srr_ids.txt"],
                    "description": "Extract SRR IDs from runinfo (deduped; fails loudly if empty)",
                    "profile_name": "minimal"
                },
                {
                    "name": "download_fastq_files",
                    "command": f"cd raw_data && cat {geo_accession}_srr_ids.txt | xargs -I{{}} sh -c 'prefetch {{}} && fasterq-dump {{}} --split-files && gzip {{}}*.fastq'",
                    "parameters": {},
                    "dependencies": ["extract_srr_ids"],
                    "outputs": ["raw_data/*.fastq.gz"],
                    "description": "Download and convert SRA files to FASTQ",
                    "profile_name": "minimal"
                }
            ]
        }
        return workflow_plan

    async def _add_analysis_steps_to_geo_workflow(self, workflow_plan: Dict[str, Any], prompt: str, file_info: Dict[str, Any]) -> Dict[str, Any]:
        """Add analysis steps to a GEO download workflow if requested.
        
        Args:
            workflow_plan: Existing workflow plan with GEO download steps
            prompt: Original user prompt
            file_info: File pattern information
            
        Returns:
            Updated workflow plan with analysis steps added
        """
        self.logger.info("Adding analysis steps to GEO download workflow")
        
        # Detect workflow type based on the prompt
        workflow_type, workflow_config = self._detect_workflow_type(prompt)
        
        # Extract reference from file_info or prompt
        reference = file_info.get("reference", "")
        if not reference:
            reference_pattern = r'reference\s+([\w\-./]+\.f(?:a|asta|na))\b'
            reference_match = re.search(reference_pattern, prompt, re.IGNORECASE)
            reference = reference_match.group(1) if reference_match else "reference.fa"
        
        # Get GEO accession from the workflow plan. Scan every step's command
        # and description for a GSE identifier — the old code only looked at
        # the "extract_srr_ids" step, which the supplementary-download path
        # never creates, so analysis steps were silently skipped.
        geo_accession = None
        for step in workflow_plan["steps"]:
            haystack = f"{step.get('command', '')} {step.get('description', '')}"
            match = re.search(r'\b(GSE\d+)\b', haystack)
            if match:
                geo_accession = match.group(1)
                break

        if not geo_accession:
            self.logger.warning("Could not extract GEO accession from workflow plan")
            return workflow_plan
            
        # Update workflow type to include analysis
        workflow_plan["workflow_type"] = f"geo_download_and_{workflow_type}"
        
        # Create directory structure for analysis
        dir_structure = " ".join(workflow_config["dir_structure"])
        for step in workflow_plan["steps"]:
            if step["name"] == "create_directories":
                step["command"] = f"{step['command']} {dir_structure}"
                break
        
        # Add analysis steps based on workflow type
        if workflow_type == "rna_seq_kallisto":
            genome = await self._validate_genome_urls(
                self._reference_genome_for(
                    prompt,
                    (file_info.get("geo_metadata") or {}).get("organism"),
                ),
            )
            if genome:
                transcriptome = "raw_data/reference/transcriptome.fa"
                self.logger.info(
                    "Detected reference genome %s — adding Ensembl download step",
                    genome["assembly"],
                )
                workflow_plan["steps"].append({
                    "name": "download_reference",
                    "command": (
                        f"mkdir -p raw_data/reference && cd raw_data/reference && "
                        f"curl -fSL -o transcriptome.fa.gz '{genome['cdna_url']}' && "
                        f"curl -fSL -o annotation.gtf.gz '{genome['gtf_url']}' && "
                        f"gunzip -f transcriptome.fa.gz annotation.gtf.gz"
                    ),
                    "parameters": {},
                    "dependencies": ["create_directories"],
                    "outputs": [transcriptome, "raw_data/reference/annotation.gtf"],
                    "description": (
                        f"Download {genome['assembly']} transcriptome cDNA and GTF from Ensembl"
                    ),
                    "profile_name": "minimal",
                })
                index_path = "raw_data/reference/transcriptome.idx"
                index_source = transcriptome
                index_deps = ["fastqc", "download_reference"]
            elif reference and reference != "reference.fa":
                # The user supplied a concrete FASTA filename in the prompt
                # (the regex above only captures real ``.fa``/``.fasta``/
                # ``.fna`` filenames). We trust them to put the file at
                # that path; index from it directly.
                index_source = reference.rstrip('.')
                index_path = f"{index_source}.idx"
                index_deps = ["fastqc"]
            else:
                # Genome NOT detected and no concrete FASTA in the prompt.
                # The previous behaviour was to emit
                # ``kallisto index -i reference.fa.idx reference.fa`` with
                # no upstream step producing ``reference.fa`` — guaranteed
                # to fail at runtime, then trigger a recovery loop that
                # fabricates increasingly nonsensical fixes (the
                # ``level.idx``/``level`` cascade you've seen). Fail loud
                # at planning time instead so the user can rephrase the
                # prompt with a recognisable assembly name (GRCh38, mm10,
                # etc.) or an explicit transcriptome path.
                supported = ", ".join(
                    sorted({a for a in self._GENOME_REFERENCES.keys()})
                )
                raise ValueError(
                    f"Cannot plan an rna_seq_kallisto workflow: prompt "
                    f"mentions no recognisable reference assembly and no "
                    f"explicit transcriptome FASTA path. Add an assembly "
                    f"name to the prompt (one of: {supported}) or include "
                    f"an explicit ``reference path/to/transcriptome.fa`` "
                    f"clause."
                )

            workflow_plan["steps"].append(
                await self._build_sample_sheet_step(geo_accession, prompt)
            )

            workflow_plan["steps"].extend([
                {
                    "name": "fastqc",
                    "command": f"cd raw_data && mkdir -p ../results/rna_seq_kallisto/fastqc && fastqc -o ../results/rna_seq_kallisto/fastqc *.fastq.gz",
                    "parameters": {},
                    "dependencies": ["download_fastq_files"],
                    "outputs": ["results/rna_seq_kallisto/fastqc"],
                    "description": "Run FastQC on FASTQ files",
                    "profile_name": "minimal"
                },
                {
                    "name": "kallisto_index",
                    "command": f"kallisto index -i {index_path} {index_source}",
                    "parameters": {},
                    "dependencies": index_deps,
                    "outputs": [index_path],
                    "description": "Create kallisto index",
                    "profile_name": "high_memory"
                },
                {
                    "name": "kallisto_quant",
                    # Self-detecting paired vs single end. ``fasterq-dump
                    # --split-files`` writes ``<srr>_1.fastq.gz`` +
                    # ``<srr>_2.fastq.gz`` for paired libraries, but a
                    # single ``<srr>.fastq.gz`` for single-end ones (e.g.
                    # GSE60450 — Fu et al. 2015 used single-end Illumina).
                    # Without this branch the kallisto_quant step
                    # mis-fires on single-end studies with
                    # "file not found raw_data/<srr>_1.fastq.gz".
                    # The fragment-length defaults (-l 200 -s 20) are
                    # the kallisto-recommended fall-backs when the
                    # library spec isn't known.
                    #
                    # Parallelism: ``xargs -P N`` runs N quant tasks
                    # concurrently within the single executor job; each
                    # kallisto uses ``-t T`` threads. Both are env-tunable
                    # via FLOWAGENT_PARALLEL_SAMPLES (default 4) and
                    # FLOWAGENT_KALLISTO_THREADS (default 2). Set them
                    # higher on big nodes (8 × 4 fits comfortably on a
                    # 192 GB / 32-core box) and to 1 × 1 on a laptop.
                    # NB: ``LocalExecutor`` runs the whole step as one
                    # subprocess, so this is the actual parallelism the
                    # cell sees. ``CGATExecutor`` would submit it as one
                    # SLURM job with the same internal fan-out — for
                    # per-job SLURM parallelism you'd need plan-time
                    # step expansion (separate piece of work).
                    "command": (
                        f"[ -s raw_data/{geo_accession}_srr_ids.txt ] || "
                        f"{{ echo 'FAIL: missing SRR list'; exit 1; }} && "
                        f"export FLOWAGENT_KALLISTO_THREADS=\"${{FLOWAGENT_KALLISTO_THREADS:-2}}\" && "
                        f"PARALLEL=\"${{FLOWAGENT_PARALLEL_SAMPLES:-4}}\" && "
                        f"xargs -P \"$PARALLEL\" -I {{}} bash -c '"
                        f"set -e; srr={{}}; "
                        f"mkdir -p results/rna_seq_kallisto/kallisto_quant/$srr; "
                        # 1: classic PE — both mates present.
                        f"if [ -f raw_data/${{srr}}_1.fastq.gz ] && [ -f raw_data/${{srr}}_2.fastq.gz ]; then "
                        f"kallisto quant -t \"$FLOWAGENT_KALLISTO_THREADS\" -i {index_path} "
                        f"-o results/rna_seq_kallisto/kallisto_quant/$srr "
                        f"raw_data/${{srr}}_1.fastq.gz raw_data/${{srr}}_2.fastq.gz; "
                        # 2: classic SE — plain ``<srr>.fastq.gz``.
                        f"elif [ -f raw_data/${{srr}}.fastq.gz ]; then "
                        f"kallisto quant -t \"$FLOWAGENT_KALLISTO_THREADS\" -i {index_path} "
                        f"-o results/rna_seq_kallisto/kallisto_quant/$srr "
                        f"--single -l 200 -s 20 raw_data/${{srr}}.fastq.gz; "
                        # 3: ``_1``-only SE. fasterq-dump --split-files
                        # writes single-read SRAs as ``<srr>_1.fastq`` on
                        # some versions, and some PE accessions land
                        # with the second mate missing. Treat the
                        # ``_1``-only case as single-end on that file
                        # rather than aborting — running on the single
                        # mate is still useful quantification.
                        f"elif [ -f raw_data/${{srr}}_1.fastq.gz ]; then "
                        f"kallisto quant -t \"$FLOWAGENT_KALLISTO_THREADS\" -i {index_path} "
                        f"-o results/rna_seq_kallisto/kallisto_quant/$srr "
                        f"--single -l 200 -s 20 raw_data/${{srr}}_1.fastq.gz; "
                        f"else echo \"FAIL: no FASTQ for $srr\"; exit 1; "
                        f"fi"
                        f"' < raw_data/{geo_accession}_srr_ids.txt"
                    ),
                    "parameters": {},
                    "dependencies": ["kallisto_index"],
                    "outputs": ["results/rna_seq_kallisto/kallisto_quant"],
                    "description": "Quantify transcripts using kallisto (xargs -P parallel, auto-detects paired vs single end)",
                    "profile_name": "multi_thread"
                },
                {
                    "name": "tximport",
                    # Self-detecting HDF5 vs plaintext output. Conda
                    # kallisto packages on some platforms (notably the
                    # nebius docker image we benchmarked on) are built
                    # without HDF5 support — they silently emit only
                    # ``abundance.tsv`` + ``run_info.json``, no
                    # ``abundance.h5``. tximport defaults to the .h5
                    # path; if it's missing the call fails with no
                    # quantifications. The R block below picks the
                    # available format per-sample, so the same step
                    # works on both kallisto builds.
                    "command": (
                        "mkdir -p results/rna_seq_kallisto/deseq2 && "
                        "Rscript -e 'library(tximport); library(rtracklayer); "
                        "gtf <- rtracklayer::import(\"raw_data/reference/annotation.gtf\"); "
                        "tx <- gtf[gtf$type == \"transcript\"]; "
                        "tx2gene <- unique(data.frame(TXNAME=tx$transcript_id, GENEID=tx$gene_id)); "
                        "tx2gene$TXNAME <- sub(\"[.].*$\", \"\", tx2gene$TXNAME); "
                        "quant_dir <- \"results/rna_seq_kallisto/kallisto_quant\"; "
                        "samples <- list.dirs(quant_dir, recursive=FALSE, full.names=FALSE); "
                        "use_h5 <- all(file.exists(file.path(quant_dir, samples, \"abundance.h5\"))); "
                        "fname <- if (use_h5) \"abundance.h5\" else \"abundance.tsv\"; "
                        "files <- setNames(file.path(quant_dir, samples, fname), samples); "
                        "cat(sprintf(\"tximport: using %s format (%d samples)\\n\", fname, length(samples))); "
                        # tximport's ``type=\"kallisto\"`` auto-detects from the
                        # file extension — .h5 and .tsv both work.
                        "txi <- tximport(files, type=\"kallisto\", tx2gene=tx2gene, ignoreTxVersion=TRUE, ignoreAfterBar=TRUE); "
                        "saveRDS(txi, \"results/rna_seq_kallisto/deseq2/txi.rds\"); "
                        "write.csv(txi$counts, \"results/rna_seq_kallisto/deseq2/gene_counts.csv\")'"
                    ),
                    "parameters": {},
                    "dependencies": ["kallisto_quant"] + (["download_reference"] if genome else []),
                    "outputs": [
                        "results/rna_seq_kallisto/deseq2/txi.rds",
                        "results/rna_seq_kallisto/deseq2/gene_counts.csv",
                    ],
                    "description": "Aggregate kallisto transcript abundance to gene level with tximport",
                    "profile_name": "default"
                },
                {
                    "name": "generate_deseq2_script",
                    "command": (
                        "python -m flowagent.utils.generate_deseq2_script "
                        "--quant-dir results/rna_seq_kallisto/kallisto_quant "
                        "--sample-sheet sample_conditions.tsv "
                        "--gtf raw_data/reference/annotation.gtf "
                        "--txi results/rna_seq_kallisto/deseq2/txi.rds "
                        "--out-csv results/rna_seq_kallisto/deseq2/deseq2_results.csv "
                        f"--prompt {shlex.quote(prompt)} "
                        "--out scripts/run_deseq2.R"
                    ),
                    "parameters": {},
                    "dependencies": ["tximport", "build_sample_sheet"],
                    "outputs": ["scripts/run_deseq2.R"],
                    "description": "Generate a bespoke DESeq2 R script tailored to this dataset via the LLM (falls back to deterministic template if generation fails)",
                    "profile_name": "default"
                },
                {
                    "name": "deseq2",
                    "command": "Rscript scripts/run_deseq2.R",
                    "parameters": {},
                    "dependencies": ["generate_deseq2_script"],
                    "outputs": ["results/rna_seq_kallisto/deseq2/deseq2_results.csv"],
                    "description": "Differential expression with DESeq2 (LLM-generated script at scripts/run_deseq2.R)",
                    "profile_name": "default"
                },
                {
                    "name": "multiqc",
                    "command": "multiqc -o results/rna_seq_kallisto/qc results/rna_seq_kallisto/fastqc results/rna_seq_kallisto/kallisto_quant",
                    "parameters": {},
                    "dependencies": ["deseq2"],
                    "outputs": ["results/rna_seq_kallisto/qc/multiqc_report.html"],
                    "description": "Generate MultiQC report",
                    "profile_name": "minimal"
                }
            ])
        elif workflow_type == "rna_seq_star":
            genome = await self._validate_genome_urls(
                self._reference_genome_for(
                    prompt,
                    (file_info.get("geo_metadata") or {}).get("organism"),
                ),
            )
            if genome:
                ref = "raw_data/reference/genome.fa"
                gtf = "raw_data/reference/annotation.gtf"
                self.logger.info(
                    "Detected reference genome %s — adding Ensembl download step",
                    genome["assembly"],
                )
                workflow_plan["steps"].append({
                    "name": "download_reference",
                    "command": (
                        f"mkdir -p raw_data/reference && cd raw_data/reference && "
                        f"curl -fSL -o genome.fa.gz '{genome['fasta_url']}' && "
                        f"curl -fSL -o transcriptome.fa.gz '{genome['cdna_url']}' && "
                        f"curl -fSL -o annotation.gtf.gz '{genome['gtf_url']}' && "
                        f"gunzip -f genome.fa.gz transcriptome.fa.gz annotation.gtf.gz"
                    ),
                    "parameters": {},
                    "dependencies": ["create_directories"],
                    "outputs": [
                        ref,
                        "raw_data/reference/transcriptome.fa",
                        gtf,
                    ],
                    "description": (
                        f"Download {genome['assembly']} genome FASTA, transcriptome cDNA and GTF from Ensembl"
                    ),
                    "profile_name": "minimal",
                })
            elif reference and reference != "reference.fa":
                # The user named a concrete genome FASTA in the prompt.
                ref = reference.rstrip('.')
                gtf = file_info.get("annotation", "") or "annotation.gtf"
            else:
                # No assembly named, none recorded for the accession and no
                # FASTA path given: a STAR index step on a ``reference.fa``
                # that nothing produces cannot run. Fail at planning time,
                # as the kallisto branch does.
                supported = ", ".join(sorted(self._GENOME_REFERENCES))
                raise ValueError(
                    f"Cannot plan an rna_seq_star workflow: prompt mentions "
                    f"no recognisable reference assembly and no explicit "
                    f"genome FASTA path, and the organism for "
                    f"{geo_accession} could not be resolved. Add an assembly "
                    f"name to the prompt (one of: {supported}) or include an "
                    f"explicit ``reference path/to/genome.fa`` clause."
                )

            workflow_plan["steps"].append(
                await self._build_sample_sheet_step(geo_accession, prompt)
            )

            star_index_deps = ["fastqc"]
            if genome:
                star_index_deps.append("download_reference")

            workflow_plan["steps"].extend([
                {
                    "name": "fastqc",
                    "command": "cd raw_data && mkdir -p ../results/rna_seq_star/fastqc && fastqc -o ../results/rna_seq_star/fastqc *.fastq.gz",
                    "parameters": {},
                    "dependencies": ["download_fastq_files"],
                    "outputs": ["results/rna_seq_star/fastqc"],
                    "description": "Run FastQC on FASTQ files",
                    "profile_name": "minimal",
                },
                {
                    "name": "star_index",
                    "command": f"STAR --runMode genomeGenerate --genomeDir results/rna_seq_star/star_index --genomeFastaFiles {ref} --sjdbGTFfile {gtf} --runThreadN 8",
                    "parameters": {},
                    "dependencies": star_index_deps,
                    "outputs": ["results/rna_seq_star/star_index"],
                    "description": "Build STAR genome index",
                    "profile_name": "high_memory",
                },
                {
                    "name": "star_align",
                    # Same xargs -P parallelism shape as kallisto_quant.
                    # STAR is more memory-hungry per task (~30 GB index
                    # resident) and uses more threads productively, so
                    # the defaults are tilted differently:
                    #   FLOWAGENT_PARALLEL_SAMPLES (default 4, shared
                    #     with kallisto — drop to 2 when STAR's 30 GB
                    #     index would push the box over)
                    #   FLOWAGENT_STAR_THREADS    (default 4 — STAR
                    #     scales to more threads than kallisto does)
                    "command": (
                        f"[ -s raw_data/{geo_accession}_srr_ids.txt ] || "
                        f"{{ echo 'FAIL: missing SRR list'; exit 1; }} && "
                        f"export FLOWAGENT_STAR_THREADS=\"${{FLOWAGENT_STAR_THREADS:-4}}\" && "
                        f"PARALLEL=\"${{FLOWAGENT_PARALLEL_SAMPLES:-4}}\" && "
                        f"xargs -P \"$PARALLEL\" -I {{}} bash -c '"
                        f"set -e; srr={{}}; "
                        # 1: classic PE — both mates present.
                        f"if [ -f raw_data/${{srr}}_1.fastq.gz ] && [ -f raw_data/${{srr}}_2.fastq.gz ]; then "
                        f"STAR --runMode alignReads --genomeDir results/rna_seq_star/star_index "
                        f"--readFilesIn raw_data/${{srr}}_1.fastq.gz raw_data/${{srr}}_2.fastq.gz "
                        f"--readFilesCommand zcat --outSAMtype BAM SortedByCoordinate "
                        f"--outFileNamePrefix results/rna_seq_star/star_align/${{srr}}_ "
                        f"--runThreadN \"$FLOWAGENT_STAR_THREADS\"; "
                        # 2: classic SE — plain ``<srr>.fastq.gz``.
                        f"elif [ -f raw_data/${{srr}}.fastq.gz ]; then "
                        f"STAR --runMode alignReads --genomeDir results/rna_seq_star/star_index "
                        f"--readFilesIn raw_data/${{srr}}.fastq.gz "
                        f"--readFilesCommand zcat --outSAMtype BAM SortedByCoordinate "
                        f"--outFileNamePrefix results/rna_seq_star/star_align/${{srr}}_ "
                        f"--runThreadN \"$FLOWAGENT_STAR_THREADS\"; "
                        # 3: ``_1``-only SE. fasterq-dump --split-files
                        # writes single-read SRAs as ``<srr>_1.fastq``
                        # on some versions (verified on GSE152418, where
                        # LibraryLayout=SINGLE in the SRA runinfo). Run
                        # as SE on that file rather than aborting.
                        f"elif [ -f raw_data/${{srr}}_1.fastq.gz ]; then "
                        f"STAR --runMode alignReads --genomeDir results/rna_seq_star/star_index "
                        f"--readFilesIn raw_data/${{srr}}_1.fastq.gz "
                        f"--readFilesCommand zcat --outSAMtype BAM SortedByCoordinate "
                        f"--outFileNamePrefix results/rna_seq_star/star_align/${{srr}}_ "
                        f"--runThreadN \"$FLOWAGENT_STAR_THREADS\"; "
                        f"else echo \"FAIL: no FASTQ for $srr\"; exit 1; "
                        f"fi"
                        f"' < raw_data/{geo_accession}_srr_ids.txt"
                    ),
                    "parameters": {},
                    "dependencies": ["star_index"],
                    "outputs": ["results/rna_seq_star/star_align"],
                    "description": "Align reads with STAR (xargs -P parallel, auto-detects paired vs single end + ``_1``-only SE)",
                    "profile_name": "multi_thread",
                },
                {
                    "name": "feature_counts",
                    "command": (
                        f"featureCounts -a {gtf} -o results/rna_seq_star/counts/counts.txt "
                        f"-p --countReadPairs -T 8 "
                        f"results/rna_seq_star/star_align/*Aligned.sortedByCoord.out.bam"
                    ),
                    "parameters": {},
                    "dependencies": ["star_align"],
                    "outputs": ["results/rna_seq_star/counts/counts.txt"],
                    "description": "Quantify gene-level counts with featureCounts",
                    "profile_name": "multi_thread",
                },
                {
                    "name": "deseq2",
                    "command": (
                        "Rscript -e 'library(DESeq2); "
                        "cts <- read.table(\"results/rna_seq_star/counts/counts.txt\", header=TRUE, row.names=1, sep=\"\\t\", comment.char=\"#\"); "
                        "cts <- cts[,6:ncol(cts)]; "
                        "coldata <- read.table(\"sample_conditions.tsv\", header=TRUE, row.names=1); "
                        "dds <- DESeqDataSetFromMatrix(countData=cts[,rownames(coldata)], colData=coldata, design=~condition); "
                        "dds <- DESeq(dds); "
                        "write.csv(as.data.frame(results(dds)), \"results/rna_seq_star/deseq2/deseq2_results.csv\")'"
                    ),
                    "parameters": {},
                    "dependencies": ["feature_counts", "build_sample_sheet"],
                    "outputs": ["results/rna_seq_star/deseq2/deseq2_results.csv"],
                    "description": "Differential expression with DESeq2 (sample_conditions.tsv built by build_sample_sheet step)",
                    "profile_name": "default",
                },
                {
                    "name": "multiqc",
                    "command": "multiqc -o results/rna_seq_star/qc results/rna_seq_star/fastqc results/rna_seq_star/star_align results/rna_seq_star/counts",
                    "parameters": {},
                    "dependencies": ["deseq2"],
                    "outputs": ["results/rna_seq_star/qc/multiqc_report.html"],
                    "description": "Generate MultiQC report",
                    "profile_name": "minimal",
                },
            ])
        elif workflow_type == "rna_seq_hisat":
            # Add RNA-seq analysis steps with HISAT2
            # Implementation for other workflow types would go here
            pass
        else:
            # No hardcoded recipe for this workflow_type (chip_seq,
            # single_cell_*, hic, custom, …). Delegate to LLM-driven
            # step generation, using the type's WORKFLOW_TYPES rules
            # as few-shot guidance — that's the architectural intent
            # behind storing example commands in WORKFLOW_TYPES.
            #
            # This mirrors how the local-files path does planning
            # (generate_workflow_plan around line 1060), so a ChIP-seq
            # prompt with a GEO accession produces the same calibre of
            # plan as a ChIP-seq prompt with FASTQs already on disk.
            rules = workflow_config.get("rules", []) if isinstance(workflow_config, dict) else []
            try:
                new_steps = await self._generate_analysis_steps_via_llm(
                    prompt=prompt,
                    geo_accession=geo_accession,
                    workflow_type=workflow_type,
                    rules=rules,
                    existing_steps=workflow_plan["steps"],
                )
            except Exception as exc:
                # Network / parse / API blowup. Surface clearly rather
                # than shipping a download-only plan that the user will
                # mistake for "completed successfully".
                raise ValueError(
                    f"LLM-driven analysis-step generation crashed for "
                    f"workflow_type={workflow_type!r}: {exc}"
                ) from exc

            if not new_steps:
                # ``_generate_analysis_steps_via_llm`` returned [] — that
                # means both the initial attempt AND the retry failed
                # validation (placeholder paths, fictional scripts,
                # unguarded loops, etc). Continuing here would ship a
                # plan with ONLY the download scaffold and no analysis,
                # which the harness then runs to "completion successfully"
                # while producing zero analysis output. Fail loud
                # instead so the user sees the actual problem.
                raise ValueError(
                    f"Could not produce a valid {workflow_type} analysis "
                    f"plan for {geo_accession} after one retry — both "
                    f"attempts failed structural validation (placeholders, "
                    f"fictional scripts, or unguarded loops). Refusing to "
                    f"ship a download-only plan that would silently appear "
                    f"to succeed. Check the prior LLM-validation warnings "
                    f"in this log for the specific violations."
                )

            workflow_plan["steps"].extend(new_steps)
            self.logger.info(
                "Added %d LLM-generated analysis steps for "
                "workflow_type=%s", len(new_steps), workflow_type,
            )

        return workflow_plan

    async def _generate_analysis_steps_via_llm(
        self, *, prompt: str, geo_accession: str, workflow_type: str,
        rules: List[str], existing_steps: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Ask the LLM to produce analysis steps for an arbitrary assay.

        Used by the GEO-download path when the detected workflow_type
        isn't one of the three hardcoded RNA-seq recipes. The LLM gets
        the existing download steps (so it knows the FASTQs land at
        ``raw_data/<SRR>_*.fastq.gz``), the rules from
        ``WORKFLOW_TYPES[workflow_type]`` as exemplars, and the
        original natural-language prompt — and returns the analysis
        steps in the standard step-dict format.

        Generated steps are validated against three failure modes that
        previously caused silent cascades: (1) placeholder paths the LLM
        forgot to fill in (``/path/to/...``, all-caps tokens like
        ``LINEAGE``); (2) for-loops over inputs that don't exist (which
        exit 0 with zero iterations); (3) referencing files at paths the
        download steps never produced (e.g. an SRR list at
        ``results/custom/metadata/`` when the actual list lives at
        ``raw_data/<ACC>_srr_ids.txt``). If validation fails on the first
        attempt, we retry once with the specific errors fed back to the
        LLM; persistent failures abort with a warning rather than ship
        a broken plan.
        """
        download_summary = "\n".join(
            f"- {s.get('name', '?')}: {s.get('description', '')[:120]}"
            for s in existing_steps
        )
        rules_block = "\n".join(f"- {r}" for r in (rules or [])) or "(no examples)"
        # Concrete upstream paths. The download scaffold writes the SRR
        # list to ``raw_data/<ACC>_srr_ids.txt`` and the FASTQs into
        # ``raw_data/`` directly. Telling the LLM these explicitly stops
        # it from inventing new paths like
        # ``results/custom/metadata/srr_ids.txt`` (which nothing creates).
        srr_list_path = f"raw_data/{geo_accession}_srr_ids.txt"
        runinfo_path = f"raw_data/{geo_accession}_runinfo.csv"
        system = (
            "You are a senior bioinformatics workflow engineer. Given a "
            "set of GEO-download steps that have already been added to a "
            "workflow plan, you must append the analysis steps required "
            "to fulfill the user's request. Emit ONLY a JSON object with "
            "a single key 'steps' whose value is a list of step dicts. "
            "Each step dict has keys: name, command, parameters, "
            "dependencies, outputs, description, profile_name.\n\n"
            "HARD RULES — violating any of these causes the plan to be "
            "rejected:\n"
            "1. NO PLACEHOLDER PATHS. Never emit ``/path/to/...``, "
            "``<your_X>``, ``REPLACE_ME``, ``TODO``, or all-caps "
            "stand-in tokens like ``LINEAGE``, ``SAMPLE_NAME``, "
            "``LINEAGE_PATTERN``. Every path must be a real file the "
            "plan creates or that exists at runtime.\n"
            "2. REFERENCE GENOMES & INDEXES MUST BE EXPLICIT. If the "
            "analysis needs a genome FASTA or aligner index (bowtie2, "
            "bwa, STAR, kallisto, salmon, hisat2), emit a step that "
            "downloads the FASTA from a real public URL (Ensembl, "
            "UCSC, GENCODE, NCBI) and a step that builds the index "
            "from it. Do NOT reference an index path that no upstream "
            "step produced.\n"
            "3. EVERY FOR-LOOP MUST GUARD ITS INPUT. A loop over a "
            "list file must check the file exists and is non-empty: "
            "``[ -s LIST ] || { echo 'FAIL: missing LIST'; exit 1; }`` "
            "before the ``for`` keyword. A loop over a glob pattern "
            "must check at least one file matched: ``shopt -s "
            "nullglob 2>/dev/null || true; files=(PATTERN); [ "
            "${#files[@]} -gt 0 ] || { echo 'FAIL: no PATTERN'; exit "
            "1; }``. Skipping work silently when inputs are missing "
            "is forbidden.\n"
            "4. USE THE EXACT UPSTREAM PATHS GIVEN BELOW. The SRR list "
            "lives at the path stated in the user message — do not "
            "invent alternative paths under ``results/.../metadata/`` "
            "or similar.\n"
            "5. EVERY STEP MUST DECLARE ITS ``outputs``. Populate the "
            "``outputs`` field with the actual file or directory paths "
            "the step produces, so the executor can validate that the "
            "step did real work.\n"
            "6. USE MACS3, NOT MACS2 for ChIP/ATAC peak calling. "
            "The bioconda ``macs2`` wheel fails on glibc≥2.31 with "
            "``ImportError: undefined symbol: __log_finite``. "
            "``macs3`` is the maintained successor with the same CLI "
            "and same narrowPeak output (``macs3 callpeak -t … -c … "
            "-f BAM -g hs -n <name> --outdir <dir>``). And NO IDR for "
            "ChIP-seq / ATAC-seq plans. The conda ``idr`` package "
            "only supports Python 3.7-3.10 and fails to install in "
            "Python 3.11+ envs (the FlowAgent default). Stop at "
            "MACS3 peak calling — single-replicate peak calls are "
            "sufficient for downstream comparison. If the prompt "
            "asks for IDR-style filtering, threshold MACS3 q-values "
            "instead (``awk '$9 > 5' peaks.narrowPeak`` for "
            "-log10(q) > 5).\n"
            "7. NEVER redirect stderr to a per-step log file with "
            "``2> path/to/X.log``. The executor captures stderr; "
            "files swallow the actual error message and leave the "
            "workflow log saying ``Error:`` (empty) when something "
            "fails. Recovery attempts then hallucinate fixes "
            "blindly. If you genuinely need a per-step log, use "
            "``2> >(tee -a X.log >&2)`` so stderr ALSO reaches the "
            "executor.\n"
            "8. DOWNLOAD STEPS MUST BE IDEMPOTENT and use curl, not "
            "wget (absent on macOS and many containers). Use "
            "``curl -fSL -o <fixed-path> <url>`` (fixed output name, "
            "fail on HTTP errors) and ``unzip -o`` / "
            "``tar --overwrite -xf`` (skip interactive overwrite "
            "prompt). For multi-GB downloads, ``curl -fSL -C - -o "
            "<fixed-path> <url>`` allows resume on retry.\n"
            "9. ARCHIVE EXTRACTION must extract into the PARENT "
            "directory, never into a same-named subdirectory. Most "
            "public archives wrap their contents in a top-level "
            "directory; extracting into ``X/`` when the archive "
            "already contains ``X/`` produces ``X/X/files…`` "
            "(double-nested) and downstream tools fail with cryptic "
            "'index not found' errors. Pattern:\n"
            "    curl -fSL -C - -o raw_data/<X>.zip <URL>\n"
            "    unzip -o -d raw_data raw_data/<X>.zip   "
            "# parent dir, archive's wrapper lands at right level\n"
            "    if [ -d raw_data/<X>/<X> ]; then\n"
            "      mv raw_data/<X>/<X>/* raw_data/<X>/ && "
            "rmdir raw_data/<X>/<X>\n"
            "    fi\n"
            "    ls raw_data/<X>/<expected-glob> > /dev/null "
            "|| { echo 'FAIL: extracted files not where expected'; "
            "exit 1; }\n"
            "10. ALIGNER STEPS MUST AUTO-DETECT PAIRED vs SINGLE-END. "
            "Public datasets are not uniformly PE — much of the older "
            "ENCODE corpus (including ENCSR000EUQ) is SE; some ENA "
            "mirrors expose SE accessions named without ``_1``; "
            "fasterq-dump emits SE data as ``<acc>_1.fastq.gz`` on "
            "some sra-tools versions. NEVER assume PE based on "
            "filename presence alone. The canonical idiom for "
            "bowtie2 / bwa / STAR / kallisto is:\n"
            "    if [ -f raw_data/${srr}_1.fastq.gz ] && "
            "[ -f raw_data/${srr}_2.fastq.gz ]; then\n"
            "      <aligner> ... -1 raw_data/${srr}_1.fastq.gz "
            "-2 raw_data/${srr}_2.fastq.gz ...\n"
            "    elif [ -f raw_data/${srr}.fastq.gz ]; then\n"
            "      <aligner> ... -U raw_data/${srr}.fastq.gz ...\n"
            "    elif [ -f raw_data/${srr}_1.fastq.gz ]; then\n"
            "      # _1-only — fasterq-dump SE quirk; treat as SE.\n"
            "      <aligner> ... -U raw_data/${srr}_1.fastq.gz ...\n"
            "    else echo 'FAIL: no FASTQ for '${srr}; exit 1; fi"
        )
        user = (
            f"Workflow type: {workflow_type}\n"
            f"GEO accession: {geo_accession}\n"
            f"Original prompt: {prompt}\n\n"
            f"UPSTREAM PATHS (already produced by the download steps — "
            f"reference these EXACTLY):\n"
            f"  SRR list:        {srr_list_path}\n"
            f"  SRA runinfo CSV: {runinfo_path}\n"
            f"  FASTQs:          raw_data/<SRR>_1.fastq.gz + "
            f"raw_data/<SRR>_2.fastq.gz   (paired)\n"
            f"                   raw_data/<SRR>.fastq.gz                "
            f"     (single-end)\n\n"
            f"Existing download steps (already in the plan):\n"
            f"{download_summary}\n\n"
            f"PARALLELISM IS MANDATORY for any per-sample work. Use "
            f"``xargs -P N`` not a sequential ``for`` loop, so the cell "
            f"can run multiple SRRs concurrently within the executor "
            f"job. The canonical idiom (also handles paired vs "
            f"single-end at runtime):\n"
            f"  [ -s {srr_list_path} ] || {{ echo 'FAIL: missing srr "
            f"list'; exit 1; }}\n"
            f"  export FLOWAGENT_<TOOL>_THREADS=\"${{FLOWAGENT_<TOOL>_THREADS:-2}}\"\n"
            f"  PARALLEL=\"${{FLOWAGENT_PARALLEL_SAMPLES:-4}}\"\n"
            f"  xargs -P \"$PARALLEL\" -I {{}} bash -c '\n"
            f"    set -e; srr={{}};\n"
            f"    if [ -f raw_data/${{srr}}_1.fastq.gz ] && [ -f raw_data/${{srr}}_2.fastq.gz ]; then\n"
            f"      <tool> ... -t \"$FLOWAGENT_<TOOL>_THREADS\" "
            f"raw_data/${{srr}}_1.fastq.gz raw_data/${{srr}}_2.fastq.gz ...\n"
            f"    elif [ -f raw_data/${{srr}}.fastq.gz ]; then\n"
            f"      <tool> ... -t \"$FLOWAGENT_<TOOL>_THREADS\" "
            f"raw_data/${{srr}}.fastq.gz ...\n"
            f"    elif [ -f raw_data/${{srr}}_1.fastq.gz ]; then\n"
            f"      # ``_1``-only SE — fasterq-dump --split-files names\n"
            f"      # single-read SRAs as ``_1.fastq.gz`` on some\n"
            f"      # versions; treat that as SE on the ``_1`` file.\n"
            f"      <tool> ... -t \"$FLOWAGENT_<TOOL>_THREADS\" "
            f"raw_data/${{srr}}_1.fastq.gz ...\n"
            f"    else echo \"FAIL: no FASTQ for $srr\"; exit 1; fi\n"
            f"  ' < {srr_list_path}\n"
            f"Substitute ``<TOOL>`` for the assay's primary tool name "
            f"(e.g. BOWTIE2, MACS2, FASTQC) and ``<tool>`` for the "
            f"binary. Pick a sensible default thread count "
            f"(``${{FLOWAGENT_BOWTIE2_THREADS:-2}}`` etc.) so the env "
            f"var has a working fallback. Sequential ``for srr in "
            f"$(cat …); do …; done`` is forbidden when there are "
            f"multiple samples — the cell would only run one task at "
            f"a time.\n\n"
            f"Tool / command exemplars for {workflow_type}:\n"
            f"{rules_block}\n\n"
            f"Each step's ``dependencies`` field must reference one of "
            f"the existing step names above OR a previously-emitted "
            f"step in this list. Place outputs under "
            f"``results/{workflow_type}/<step-specific-subdir>/``.\n"
            f"Append a final ``multiqc`` step that aggregates all "
            f"per-step reports.\n"
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ]
        # First attempt
        steps = await self._llm_steps_attempt(messages)
        if not self._validator_any_enabled():
            self.logger.info(
                "Command validator disabled; skipping autofix + validation "
                "on analysis-steps plan",
            )
            return steps
        for note in self._autofix_generated_steps(steps):
            self.logger.info("Auto-fix: %s", note)
        errors = self._validate_generated_steps(steps, srr_list_path)
        if not errors:
            return steps
        if not self._validator_retry_enabled():
            self.logger.info(
                "Analysis-steps validation found %d issue(s) but retry is "
                "disabled — shipping autofixed plan",
                len(errors),
            )
            return steps

        # Single retry, feeding the specific violations back to the LLM.
        self.logger.warning(
            "LLM analysis-steps validation failed (attempt 1): %s — retrying",
            "; ".join(errors[:5]),
        )
        retry_msg = (
            "Your previous response violated the hard rules. Specific "
            "violations:\n" + "\n".join(f"- {e}" for e in errors) +
            "\n\nRegenerate the entire ``steps`` list, fixing every "
            "violation. Same JSON schema as before."
        )
        messages.append({"role": "assistant", "content": json.dumps({"steps": steps})})
        messages.append({"role": "user", "content": retry_msg})
        steps = await self._llm_steps_attempt(messages)
        for note in self._autofix_generated_steps(steps):
            self.logger.info("Auto-fix: %s", note)
        errors = self._validate_generated_steps(steps, srr_list_path)
        if errors:
            self.logger.warning(
                "LLM analysis-steps validation failed after retry: %s — "
                "aborting analysis-step generation rather than shipping a "
                "broken plan", "; ".join(errors[:5]),
            )
            return []
        return steps

    async def _llm_steps_attempt(
        self, messages: List[Dict[str, str]],
    ) -> List[Dict[str, Any]]:
        """One round-trip to the LLM that returns parsed step dicts.

        Returns ``[]`` on any parse / schema failure; the caller decides
        whether to retry. Kept as a tiny helper so the validation +
        retry logic in the caller stays readable.
        """
        reply = await self._call_openai(messages)
        cleaned = self._clean_llm_response(reply)
        m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if not m:
            self.logger.warning("LLM analysis-steps reply has no JSON object")
            return []
        try:
            obj = json.loads(self._repair_truncated_json(m.group(0)))
        except json.JSONDecodeError as exc:
            self.logger.warning("LLM analysis-steps JSON parse failed: %s", exc)
            return []
        steps = obj.get("steps", [])
        if not isinstance(steps, list):
            return []
        valid: List[Dict[str, Any]] = []
        for s in steps:
            if not isinstance(s, dict):
                continue
            if not s.get("name") or not s.get("command"):
                continue
            s.setdefault("parameters", {})
            s.setdefault("dependencies", [])
            s.setdefault("outputs", [])
            s.setdefault("description", "")
            s.setdefault("profile_name", "default")
            valid.append(s)
        self._note_model_steps(valid)
        return valid

    @staticmethod
    def _validator_autofix_enabled() -> bool:
        from .validator_flags import validator_autofix_enabled
        return validator_autofix_enabled()

    @staticmethod
    def _validator_retry_enabled() -> bool:
        from .validator_flags import validator_retry_enabled
        return validator_retry_enabled()

    @staticmethod
    def _validator_any_enabled() -> bool:
        from .validator_flags import validator_any_enabled
        return validator_any_enabled()

    def _run_command_validator_on_steps(
        self,
        steps: List[Dict[str, Any]],
        *,
        srr_list_path=None,
        context: str = "plan",
    ) -> List[str]:
        """Autofix (optional) then validate. Returns command-level failures."""
        if not self._validator_any_enabled():
            self.logger.info(
                "Command validator disabled (%s); skipping autofix + validation",
                context,
            )
            return []
        if self._validator_autofix_enabled():
            for note in self._autofix_generated_steps(steps):
                self.logger.info("Auto-fix (%s): %s", context, note)
        failures = self._validate_generated_steps(steps, srr_list_path=srr_list_path)
        if failures and not self._validator_retry_enabled():
            self.logger.info(
                "Command validator found %d issue(s) on %s but retry is "
                "disabled — not feeding back to LLM",
                len(failures), context,
            )
        return failures

    @staticmethod
    def _validator_enabled() -> bool:
        """Legacy monolithic gate — True when autofix OR retry is enabled.

        Prefer ``_validator_autofix_enabled`` / ``_validator_retry_enabled``.
        """
        from .validator_flags import validator_any_enabled
        return validator_any_enabled()

    def _autofix_generated_steps(
        self, steps: List[Dict[str, Any]],
    ) -> List[str]:
        """Auto-correct deterministically-fixable LLM mistakes in-place.

        Returns a list of human-readable notes describing every
        transform applied (logged at INFO; not surfaced to the LLM as
        violations). Only transforms where we KNOW the right answer:

          - First-token typo. If the first content token of a command
            is a close (Damerau-Levenshtein ≤ 2) match to a known
            bioinformatics tool, we rewrite it to the correction.
            ``kalsito quant ...`` → ``kallisto quant ...``,
            ``mac3 callpeak ...`` → ``macs3 callpeak ...``. Driven by
            the same hallucination classifier the benchmark scorer
            uses (see ``flowagent.tool_catalog``). Skipped for
            shell builtins / runner tokens (``Rscript``, ``python``,
            ``mkdir`` …) where the first token isn't the bioinfo tool
            anyway.

          - Archive-nesting antipattern. ``unzip -d X/Y X.zip`` (or
            ``tar -C X/Y X.tar.gz``) where ``Y == basename(X.zip)``
            gets rewritten to ``unzip -d <archive_parent> X.zip``,
            which is the canonical safe extraction target. The LLM
            has demonstrated (across multiple sessions) that even
            with a precise fix-suggestion in the validator it gets
            stuck producing variants of the same wrong path. Rather
            than rejecting the plan and retrying (which loops), we
            just rewrite the command and continue.

          - ``\\n``-literal-escape bug. Some LLMs emit multi-line
            shell scripts with the literal two-character sequence
            ``\\n`` instead of actual newlines (a JSON-escape
            confusion: ``"abc\\\\n"`` in the JSON becomes ``"abc\\n"``
            after parsing, which bash sees as a literal backslash-n
            and chokes with ``syntax error: unexpected end of file``
            on the now-collapsed control-flow blocks). When the
            command has zero real newlines AND contains literal
            ``\\n`` directly adjacent to bash control-flow keywords
            (``while``, ``do``, ``done``, ``if``, ``then``, ``fi``,
            ``for``, ``else``, ``elif``), replace each literal
            ``\\n`` with a real newline.

        Other antipatterns (sequential for-loops → xargs -P,
        fictional scripts → heredoc-write step) are NOT auto-fixed:
        the right transformation requires understanding intent that
        we don't safely have. Those still go through the validator
        + retry path.
        """
        notes: List[str] = []
        ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".zip", ".tar")
        # Match any -d/-C path and any archive path; rewrite when
        # the dst basename equals the archive stem.
        d_flag_re = re.compile(r"((?:^|\s)(?:-d|-C)\s+)([\w./\-]+)")
        archive_re = re.compile(r"\b[\w./\-]+\.(?:tar\.gz|tgz|zip|tar)\b")

        # ── Pre-pass: first-token typo correction ──────────────────
        # Driven by the shared hallucination classifier in
        # flowagent.tool_catalog so the planner uses the *same* known-
        # tools snapshot the benchmark scorer judges against. Lazy-
        # imported because the classifier loads ~16k tool names from
        # known_tools.yaml on first call.
        try:
            from ..tool_catalog import (  # type: ignore
                _classify_unknown_token,
                _load_known_tools,
                _normalise_tool_name,
                _RUNNER_TOKENS,
                _SHELL_TOKENS,
            )
            _known = _load_known_tools()
        except Exception:
            _known = None

        if _known:
            # First content token: skip leading env-var assignments
            # (``FOO=bar tool …``) which bash treats as variable
            # bindings, not commands. Also skip wrapper invocations
            # where the bioinfo tool isn't actually the first token.
            _first_tok_re = re.compile(
                r"^\s*(?:[A-Z_][A-Z0-9_]*=\S+\s+)*(\S+)"
            )
            for step in steps:
                cmd = step.get("command", "") or ""
                if not cmd:
                    continue
                m = _first_tok_re.match(cmd)
                if not m:
                    continue
                first = m.group(1)
                # Strip a trailing colon (LLMs sometimes echo labels).
                first_clean = first.rstrip(":,")
                normalised = _normalise_tool_name(first_clean)
                if not normalised:
                    continue
                # Don't touch known tools, runners, or shell builtins.
                if normalised in _known:
                    continue
                if normalised in _RUNNER_TOKENS or normalised in _SHELL_TOKENS:
                    continue
                # Path-like tokens are handled by the validator's
                # placeholder rule, not here.
                if "/" in first_clean or "$" in first_clean:
                    continue
                category, correction = _classify_unknown_token(first_clean, _known)
                if category != "typo" or not correction:
                    continue
                # Rewrite only the first occurrence so we don't munge
                # later mentions of the same string in flag values or
                # paths.
                start, end = m.start(1), m.start(1) + len(first_clean)
                step["command"] = cmd[:start] + correction + cmd[end:]
                notes.append(
                    f"step '{step.get('name', '?')}': corrected typo "
                    f"``{first_clean}`` → ``{correction}`` "
                    f"(Damerau-Levenshtein match against known-tools "
                    f"snapshot)"
                )

        # ``\n``-literal-to-newline detection: when the command has
        # no real newlines, contains the literal two-char sequence
        # ``\n``, AND that literal sits next to bash control-flow
        # keywords, it's the JSON-escape bug. Tight pattern to avoid
        # rewriting legitimate ``printf 'foo\n'`` strings.
        BASH_CTRL = (
            r"(?:while|do|done|then|fi|else|elif|for|case|esac|"
            r"if\s|read\s)"
        )
        nl_lit_ctrl_re = re.compile(
            rf"\\n\s*{BASH_CTRL}|{BASH_CTRL}\s*\\n",
        )

        for step in steps:
            cmd = step.get("command", "") or ""

            # ── Pass 1: \n-literal escape bug ──────────────────────
            if "\n" not in cmd and "\\n" in cmd and nl_lit_ctrl_re.search(cmd):
                fixed = cmd.replace("\\n", "\n")
                step["command"] = fixed
                notes.append(
                    f"step '{step.get('name', '?')}': replaced "
                    f"{cmd.count(chr(92) + 'n')} literal ``\\n`` "
                    f"with real newlines (JSON-escape bug — bash "
                    f"would have failed with ``unexpected end of "
                    f"file`` on the collapsed control-flow blocks)"
                )
                cmd = fixed  # use fixed cmd for subsequent passes

            # ── Pass 2: archive-nesting antipattern ────────────────
            archive_paths = archive_re.findall(cmd)
            if not archive_paths:
                continue

            def _rewrite(match):
                prefix, dst = match.group(1), match.group(2)
                dst_name = os.path.basename(dst.rstrip("/"))
                for src in archive_paths:
                    src_base = os.path.basename(src)
                    src_stem = src_base
                    for suf in ARCHIVE_SUFFIXES:
                        if src_base.endswith(suf):
                            src_stem = src_base[: -len(suf)]
                            break
                    if dst_name == src_stem:
                        new_dst = (
                            os.path.dirname(src.rstrip("/")) or "."
                        )
                        notes.append(
                            f"step '{step.get('name', '?')}': "
                            f"rewrote archive extraction target "
                            f"``{prefix.strip()} {dst}`` → "
                            f"``{prefix.strip()} {new_dst}`` "
                            f"(was double-nesting "
                            f"``{dst}/{src_stem}/…``)"
                        )
                        return f"{prefix}{new_dst}"
                return match.group(0)

            new_cmd = d_flag_re.sub(_rewrite, cmd)
            if new_cmd != cmd:
                step["command"] = new_cmd

        return notes

    def _validate_generated_steps(
        self, steps: List[Dict[str, Any]],
        srr_list_path: Optional[str] = None,
        existing_steps: Optional[List[Dict[str, Any]]] = None,
    ) -> List[str]:
        """Scan LLM-generated steps for the failure modes that caused
        the silent cascades we've seen.

        Returns a list of human-readable violations. Empty list = clean.
        Catches:
          - placeholder paths (``/path/to/X``, ``<your_X>``, ``REPLACE_ME``)
          - all-caps placeholder tokens (``LINEAGE``, ``SAMPLE_NAME``,
            ``LINEAGE_PATTERN``) used as bare identifiers in commands
          - ``for x in $(cat FILE)`` with no preceding ``[ -s FILE ]`` /
            ``[ -f FILE ]`` guard in the same command
          - ``for x in glob/*.ext`` with no nullglob/``-e`` guard
          - referencing an SRR list at any path other than the one the
            download scaffold actually produces (only checked when
            ``srr_list_path`` is provided — i.e. on the GEO path)
          - ``python <relative.py>`` / ``Rscript <relative.R>`` etc.
            where no step in the plan writes that script (caught the
            10X PBMC ``python scripts/scanpy_qc_filtering.py`` cascade)
          - ``unzip -d X X.zip`` / ``tar -C X X.tar.gz`` antipattern
            where the target directory name matches the archive stem
            and the archive contains a wrapper of the same name —
            produces double-nesting that downstream tools can't see
            (caught the recurring GRCh38_noalt_as bowtie2-index
            extraction cascade)
          - role-name globs (``*chip*.fastq.gz``, ``*input*.bam``)
            for public datasets where files are accession-named.
            ENCODE, GEO, SRA and ENA all name files by accession
            (``ENCFF…``, ``SRR…``), so the role distinction lives in
            metadata, not the filename. The right pattern is a
            metadata-derived list step writing ``chip_fastqs.txt`` /
            ``input_fastqs.txt``, then downstream steps READ the
            list (caught the ENCSR000EUQ alignment glob cascade)

        Each violation tells the LLM what to fix in plain English so
        the retry message is actionable.
        """
        if not steps:
            return ["no steps generated"]

        violations: List[str] = []
        # Combined output set: every path declared by any step, plus
        # every path declared by the upstream ``existing_steps`` (the
        # GEO-download scaffold steps the analysis-step generator runs
        # after). A script invocation is fictional iff its target
        # doesn't appear in this set.
        produced_paths: set = set()
        for s in (existing_steps or []) + steps:
            for out in (s.get("outputs") or []):
                produced_paths.add(str(out))
                # Also accept the basename — handy when a step writes
                # ``scripts/foo.py`` and a later step calls ``python
                # foo.py`` from inside ``scripts/`` (rare but valid).
                produced_paths.add(os.path.basename(str(out)))

        # Placeholders we should never see.
        placeholder_re = re.compile(
            r"(/path/to/|<your_|<YOUR_|<replace|<TODO|REPLACE_ME|"
            r"\bTODO\b|\bFIXME\b|\bplaceholder\b)",
            re.IGNORECASE,
        )
        # All-caps tokens that look like LLM stand-ins. We allow common
        # legitimate caps (env vars, shell builtins, tool names) via a
        # block-list. The pattern matches >=4-char ALL-CAPS tokens with
        # underscores.
        allowlist = {
            # Shell / OS
            "PATH", "HOME", "USER", "PWD", "SHELL", "TMPDIR", "LANG",
            "PYTHONPATH", "JAVA_HOME", "LD_LIBRARY_PATH",
            "BASH", "TRUE", "FALSE", "NULL",
            # File extensions
            "BAM", "FASTQ", "FASTA", "VCF", "BED", "GTF", "GFF",
            "TSV", "CSV", "JSON", "GZ", "TXT", "HTML", "PDF",
            # Database / accession namespaces
            "GEO", "SRA", "SRR", "ERR", "DRR", "ENA", "ENCODE",
            "GRCH37", "GRCH38", "GRCM38", "GRCM39", "DNA", "RNA", "NA",
            # Bioinformatics assay / sample-type abbreviations
            # (used as bare tokens in real pipelines for sample groups,
            # control labels, intermediate filename stems — flagging
            # them as placeholders rejects valid plans)
            "CHIP", "ATAC", "WGBS", "RRBS", "MEDIPSEQ", "MEDIP",
            "SCRNA", "SCATAC", "BULK", "INPUT", "CONTROL",
            "TREATED", "UNTREATED", "MOCK", "IGG", "PEAKS",
            "MERGED", "DEDUP", "SORTED", "FILTERED", "TRIMMED",
            "ChIP", "ATAC", "RNA_SEQ",  # mixed-case forms
            # Generic technical
            "ID", "IDS", "QC", "PCR",
            "FAIL", "ERROR", "FATAL", "INFO", "DEBUG", "WARN",
            "REMOVE_DUPLICATES", "OUTPUT", "REF",  # used in our own guards
        }
        caps_token_re = re.compile(r"\b([A-Z][A-Z0-9_]{3,})\b")

        # Unguarded ``for VAR in $(cat FILE)`` — the FILE must appear in
        # a ``[ -s FILE ]`` or ``[ -f FILE ]`` test earlier in the same
        # command, OR be the canonical srr list path (which the download
        # scaffold guards on the producing side).
        cat_loop_re = re.compile(
            r"for\s+\w+\s+in\s+\$\(\s*cat\s+([^\s\)]+)\s*\)",
        )

        # Unguarded ``for VAR in PATTERN/*.ext`` — must be preceded by
        # nullglob OR by an explicit ``[ -e PATTERN/*.ext ]`` test, OR
        # have ``[ -e "$VAR" ] || continue`` style INSIDE the loop body
        # is NOT acceptable on its own (that's the silent-skip pattern).
        glob_loop_re = re.compile(
            r"for\s+\w+\s+in\s+([^\s;]*\*[^\s;]*)",
        )

        # Role-name globs (``*chip*.fastq.gz``, ``*input*.bam``, …)
        # almost never match real-world public datasets. ENCODE files
        # are accession-named (``ENCFF000WVS.fastq.gz``); SRA files
        # are SRR-named; ENA files are ENA-accession-named. The
        # chip/input/control/treated distinction lives in metadata
        # (ENCODE API ``controlled_by``, SRA ``LibraryStrategy``,
        # GEO SOFT ``characteristics``), not the filename. When the
        # LLM emits ``*chip*.fastq.gz``, the glob silently expands to
        # nothing and the step fails with an empty error or — worse
        # — produces no output and is reported as recovered. The
        # correct pattern is to write a metadata-derived role->files
        # mapping (``chip_fastqs.txt`` / ``input_fastqs.txt``) and
        # have downstream steps READ the list, not re-glob.
        ROLE_TOKENS = (
            "chip", "input", "control", "treated", "untreated",
            "mock", "igg", "sample", "replicate",
        )
        role_glob_re = re.compile(
            r"(?<![A-Za-z0-9])\*(?:[A-Za-z0-9_-]*?)(?:" +
            "|".join(ROLE_TOKENS) +
            r")(?:[A-Za-z0-9_-]*?)\*\.(?:fastq|fq|bam|sam|fastq\.gz|fq\.gz)\b",
            re.IGNORECASE,
        )

        for step in steps:
            name = step.get("name", "?")
            cmd = step.get("command", "") or ""

            # --- Placeholder paths ----------------------------------
            for m in placeholder_re.finditer(cmd):
                violations.append(
                    f"step '{name}' contains placeholder text "
                    f"'{m.group(0)}' — replace with the real path or "
                    f"emit a step that creates it"
                )

            # --- All-caps stand-in tokens ---------------------------
            # Caps tokens with digits embedded are real accessions
            # (GSE74912, SRR1552447, ENCFF001TDO, ENCSR000EUQ, …) — not
            # placeholders. The LLM emits these in URL paths
            # (``/files/ENCFF001TDO/@@download/…``) and filenames
            # (``GSE74912.bam``) — they need to pass regardless of the
            # surrounding character. Bare alphabetic caps tokens like
            # ``LINEAGE`` / ``SAMPLE_NAME`` / ``LINEAGE_PATTERN`` have
            # no digits and remain caught.
            #
            # Also skip tokens that appear in shell-variable contexts:
            # ``$VAR`` / ``${VAR}`` / ``"$VAR"`` (variable reference)
            # ``export VAR`` / ``VAR=…`` (assignment).
            accession_re = re.compile(r"\d")
            for m in caps_token_re.finditer(cmd):
                tok = m.group(1)
                if tok in allowlist:
                    continue
                start, end = m.span()
                # Real accession — caps + digits embedded.
                if accession_re.search(tok):
                    continue
                # Variable reference: char immediately before token is
                # ``$`` or ``{`` (the latter inside ``${...}``).
                if start > 0 and cmd[start - 1] in "${":
                    continue
                # Variable assignment: token followed by ``=``.
                if end < len(cmd) and cmd[end] == "=":
                    continue
                # ``export FOO`` / ``export FOO=…`` — preceding word.
                pre_window = cmd[max(0, start - 12): start]
                if re.search(r"\b(?:export|unset|local|readonly)\s+$", pre_window):
                    continue
                violations.append(
                    f"step '{name}' uses bare all-caps token "
                    f"'{tok}' which looks like a placeholder — replace "
                    f"with a real value or shell variable"
                )

            # --- ``cat`` loops --------------------------------------
            # Two failure modes:
            #   (a) unguarded loop input → silent zero-iteration success
            #   (b) sequential ``for srr in $(cat …); do …; done`` over
            #       the per-sample list → no parallelism, the cell only
            #       runs one task at a time. Per-sample work must use
            #       ``xargs -P`` so the cell uses all the cores it has.
            for m in cat_loop_re.finditer(cmd):
                listfile = m.group(1)
                pre = cmd[: m.start()]
                guarded = (
                    listfile == srr_list_path  # canonical, guarded by extract_srr_ids
                    or re.search(
                        rf"\[\s+-[sf]\s+{re.escape(listfile)}\s+\]", pre,
                    )
                )
                if not guarded:
                    violations.append(
                        f"step '{name}' loops over $(cat {listfile}) "
                        f"with no ``[ -s {listfile} ] || exit 1`` "
                        f"guard before the loop — empty file would "
                        f"cause zero iterations + silent success"
                    )
                # Reject sequential per-sample loops regardless of
                # guarding. The xargs -P pattern is the canonical form
                # and lets the cell use all its cores.
                violations.append(
                    f"step '{name}' uses sequential ``for $(cat "
                    f"{listfile}); do …; done`` for per-sample work. "
                    f"Per-sample work must use ``xargs -P "
                    f"\"$FLOWAGENT_PARALLEL_SAMPLES\" -I {{}} bash -c "
                    f"'…' < {listfile}`` so multiple samples run "
                    f"concurrently — sequential loops bottleneck the "
                    f"whole cell on one task at a time"
                )

            # --- Unguarded glob loop --------------------------------
            # Skip Python-syntax matches: ``for x in glob.glob('…'):``
            # has a ``*`` in the pattern but is not bash. That's a
            # different (uglier) bug — Python code in a shell command —
            # and the all-caps / fictional-script checks above will
            # surface it more usefully than this heuristic.
            for m in glob_loop_re.finditer(cmd):
                pattern = m.group(1)
                if pattern.endswith(":") or "glob.glob(" in pattern or "(" in pattern:
                    continue
                pre = cmd[: m.start()]
                has_nullglob = "nullglob" in pre
                has_existence = re.search(
                    rf"\[\s+-e\s+{re.escape(pattern)}\s+\]", pre,
                )
                # An in-loop ``[ -e "$bam" ] || continue`` is the
                # *silent-skip* anti-pattern and does NOT count.
                if not (has_nullglob or has_existence):
                    violations.append(
                        f"step '{name}' loops over glob '{pattern}' "
                        f"with no ``shopt -s nullglob`` and no "
                        f"``[ -e {pattern} ]`` guard — empty match "
                        f"would silently skip work"
                    )

            # --- SRR list path drift --------------------------------
            # Only relevant on the GEO path. When ``srr_list_path`` is
            # None (inferred-download path, no SRA layer), skip.
            if srr_list_path:
                for m in re.finditer(r"[\w\-./]*srr[_\-]?ids?[\w\-./]*\.txt", cmd, re.IGNORECASE):
                    wrong_path = m.group(0)
                    if wrong_path != srr_list_path:
                        violations.append(
                            f"step '{name}' references SRR list at "
                            f"'{wrong_path}' but the download scaffold "
                            f"writes it to '{srr_list_path}' — use the "
                            f"canonical path"
                        )

            # --- Fictional script invocations -----------------------
            # ``python scripts/foo.py`` (or Rscript, bash, perl, …) at
            # a relative path that no step in the plan declares as an
            # output. Caught the 10X PBMC cascade where the LLM emitted
            # three separate ``python scripts/scanpy_*.py`` steps for
            # scripts no step ever writes. We allow:
            #   - absolute paths (``python /opt/.../foo.py``)
            #   - module / one-liner forms (``python -m X``, ``-c '…'``)
            #   - paths matching anything in the produced-paths set
            # Note: tools shipping their own helpers (``flowagent.utils``)
            # use ``python -m`` and are unaffected.
            script_invoke_re = re.compile(
                r"\b(python3?|Rscript|bash|sh|perl|julia)\s+"
                r"(?!-[mc]\b)(?!/)"  # not a flag, not absolute path
                r"([A-Za-z0-9_./\-]+\.(?:py|R|sh|bash|pl|jl))\b"
            )
            for m in script_invoke_re.finditer(cmd):
                interp, script_path = m.group(1), m.group(2)
                if script_path in produced_paths:
                    continue
                if os.path.basename(script_path) in produced_paths:
                    continue
                violations.append(
                    f"step '{name}' invokes ``{interp} {script_path}`` "
                    f"but no step in the plan writes that script. "
                    f"Either inline the logic with ``{interp} -c '...'`` "
                    f"OR add an upstream step that produces "
                    f"``{script_path}`` (e.g. with a heredoc) and "
                    f"declares it in ``outputs``"
                )

            # --- Role-name FASTQ/BAM globs --------------------------
            # ``*chip*.fastq.gz`` / ``*input*.bam`` etc. don't match
            # real public datasets (accession-named files). Reject and
            # tell the LLM to consume the metadata-derived list it
            # almost certainly produced upstream.
            for m in role_glob_re.finditer(cmd):
                bad_glob = m.group(0)
                violations.append(
                    f"step '{name}' globs ``{bad_glob}`` for role-named "
                    f"FASTQ/BAM files. Public datasets (ENCODE, GEO, "
                    f"SRA, ENA) name files by accession "
                    f"(``ENCFF000WVS.fastq.gz``, ``SRR12007821.fastq.gz``) "
                    f"— role globs almost never match and the step "
                    f"silently fails with empty input. Use the "
                    f"metadata-derived role→file list produced by an "
                    f"upstream split step (e.g. "
                    f"``raw_data/chip_fastqs.txt`` from a Python step "
                    f"that parses the ENCODE API ``controlled_by`` "
                    f"field), and have this step READ that list with "
                    f"``while read fq; do ...; done < "
                    f"raw_data/chip_fastqs.txt``."
                )

            # --- Archive extraction nesting antipattern --------------
            # ``unzip -d X X.zip`` (or ``tar -C X X.tar.gz``) where the
            # target directory's basename matches the archive's stem
            # produces double-nesting when the archive contains a
            # wrapper directory of the same name (the common case for
            # genome-idx, refgenie, ENA mirrors). Bowtie2/STAR/etc.
            # then fail with "index not found". Robust against either
            # arg order: ``-d X X.zip`` and ``X.tar.gz -C X`` both
            # match.
            #
            # Find each ``-d <path>`` / ``-C <path>`` and each
            # archive-suffixed path in the command; whenever any
            # destination basename matches any archive stem, flag it.
            dst_paths = [
                m.group(1) for m in re.finditer(
                    r"(?:^|\s)(?:-d|-C)\s+([\w./\-]+)", cmd,
                )
            ]
            archive_paths = [
                m.group(0) for m in re.finditer(
                    r"\b[\w./\-]+\.(?:tar\.gz|tgz|zip|tar)\b", cmd,
                )
            ]
            ARCHIVE_SUFFIXES = (".tar.gz", ".tgz", ".zip", ".tar")
            for dst in dst_paths:
                dst_name = os.path.basename(dst.rstrip("/"))
                for src in archive_paths:
                    src_base = os.path.basename(src)
                    src_stem = src_base
                    for suf in ARCHIVE_SUFFIXES:
                        if src_base.endswith(suf):
                            src_stem = src_base[: -len(suf)]
                            break
                    if dst_name == src_stem:
                        # Suggest extracting into the directory that
                        # CONTAINS the archive — that's the canonical
                        # safe spot, because the archive's own wrapper
                        # ``<src_stem>/`` lands at the right level.
                        # ``os.path.dirname(dst)`` is wrong because the
                        # LLM keeps producing deeper wrong dst paths
                        # each retry, and the parent of a wrong path
                        # is still wrong (``raw_data/X/X`` → ``raw_data/X``
                        # is STILL the same-name antipattern).
                        archive_dir = os.path.dirname(src.rstrip("/")) or "."
                        violations.append(
                            f"step '{name}' extracts ``{src}`` into "
                            f"``{dst}`` — a same-named target "
                            f"directory. Most public archives contain "
                            f"a wrapper directory matching their "
                            f"name, so this produces double-nesting "
                            f"``{dst}/{src_stem}/files…`` and "
                            f"downstream tools fail with cryptic "
                            f"'not found' errors. Fix: extract into "
                            f"the directory that CONTAINS the archive "
                            f"(``-d {archive_dir}`` / "
                            f"``-C {archive_dir}``). The archive's own "
                            f"wrapper ``{src_stem}/`` will then land "
                            f"as ``{archive_dir}/{src_stem}/``, where "
                            f"downstream tools expect it. Verify with "
                            f"``ls {archive_dir}/{src_stem}/<expected-glob> "
                            f"> /dev/null || {{ echo FAIL; exit 1; }}``."
                        )
                        break  # one violation per dst is enough

        return violations

    async def analyze_run_prompt(self, prompt: str) -> Dict[str, Any]:
        """Analyze the prompt to extract options for running a workflow."""
        analysis_prompt = f"""
        Analyze the following prompt to extract options for running a workflow.
        Extract the following options if provided:
        - checkpoint_dir
        - resume

        Prompt: {prompt}

        Return the result as a JSON object with the following structure:
        {{
            "prompt": "original prompt",
            "checkpoint_dir": "extracted checkpoint directory" or null,
            "resume": true or false,
            "success": true or false
        }}

        "success" should be true if the prompt is successfully analyzed, false otherwise.

        Do not output any markdown formatting or additional text. Return only JSON.

        If the prompt given is entirely unrelated to running a workflow, set "success" to false.

        You should only set "success" to true when you are confident that the prompt is correctly analyzed.

        With the "run" action, you need a prompt, and optionally BOTH a checkpoint directory and 
        an indication the user does or doesn't want to resume an existing workflow.

        With the "analyze" action, you need a prompt, an analysis directory, optionally an indication 
        the user does or doesn't want to save an analysis report, and optionally an indication the
        user does or doesn't want to resume an existing workflow. 

        If you are being asked to generate a title, set "success" to false.
"""

        messages = [
            {
                "role": "system",
                "content": "You are an expert in analyzing prompts for workflow management.",
            },
            {"role": "user", "content": analysis_prompt},
        ]

        response = await self._call_openai(
            messages,
            model=settings.OPENAI_MODEL,
        )
        self.logger.info(f"Analysis response: {response}")
        analysis = json.loads(response)

        return analysis

    async def analyze_analyze_prompt(self, prompt: str) -> Dict[str, Any]:
        """Analyze the prompt to extract options for analyzing a workflow."""
        analysis_prompt = f"""
        Analyze the following prompt to extract options for analyzing a workflow.
        Extract the following options if provided:
        - analysis_dir
        - save_report

        Prompt: {prompt}

        Return the result as a JSON object with the following structure:
        {{
            "prompt": "original prompt",
            "analysis_dir": "extracted analysis directory" or null,
            "save_report": true or false,
            "success": true or false
        }}

        "success" should be true if the prompt is successfully analyzed, false otherwise.

        Do not output any markdown formatting or additional text. Return only JSON.

        If the prompt given is entirely unrelated to analyzing a workflow, set "success" to false.

        You should only set "success" to true when you are confident that the prompt is correctly analyzed.
        """

        messages = [
            {
                "role": "system",
                "content": "You are an expert in analyzing prompts for workflow management.",
            },
            {"role": "user", "content": analysis_prompt},
        ]

        response = await self._call_openai(
            messages,
            model=settings.OPENAI_MODEL,
        )
        self.logger.info(f"Analysis response: {response}")
        analysis = json.loads(response)

        return analysis

    def _get_workflow_prompt(
        self, workflow_type: str, input_files: List[str], reference: str
    ) -> str:
        """Get workflow-specific prompt."""
        if not input_files:
            return ""

        # Extract base sample name from first file
        sample_name = input_files[0]
        for suffix in [".fastq.1.gz", ".fastq.2.gz", ".fq.1.gz", ".fq.2.gz"]:
            if sample_name.endswith(suffix):
                sample_name = sample_name[: -len(suffix)]
                break

        if workflow_type == "rna_seq_kallisto":
            return f"""Generate a Kallisto RNA-seq workflow using:
Input files: {' '.join(input_files)}
Reference: {reference}
Sample name: {sample_name}

The workflow should:
1. Create output directories
2. Run FastQC on input files
3. Create Kallisto index
4. Run Kallisto quantification
5. Generate MultiQC report

Use the exact sample name '{sample_name}' for output directories."""
        else:
            return ""
