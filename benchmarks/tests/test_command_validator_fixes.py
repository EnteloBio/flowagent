"""Command-checker false alarms found in the December 2026 planning rerun."""

import pytest

from harness.command_validator import validate_command


def errors(cmd):
    return [e for _, e in validate_command(cmd) if e]


@pytest.mark.parametrize("cmd", [
    # reads the aligner's output through a pipe
    "bowtie2 -x idx -1 a_R1.fq.gz -2 a_R2.fq.gz | samtools sort -@ 4 -o a.bam",
    "minimap2 -ax map-ont ref.mmi reads.fq.gz | samtools sort -@ 4 -m 2G -o out.bam",
    # operators inside a quoted awk program are not command separators
    "samtools view -h in.bam | awk 'BEGIN{OFS=\"\\t\"} $1 ~ /^@/ || $3 != \"chrM\"' | samtools view -b -o out.bam -",
    "busco -i asm.fa -m genome --auto-lineage-euk -c 8 -o busco_out",
    "busco --download eukaryota_odb10 --download_path dl",
    "samtools --version", "fastqc --version", "htseq-count --help",
    "gatk SelectVariants -V in.vcf.gz -select-type SNP -O snps.vcf.gz",
    "gatk VariantFiltration -V snps.vcf.gz -filter 'QD < 2.0' --filter-name QD2 -O f.vcf.gz",
    "gatk AnalyzeCovariates -bqsr recal.table -plots plots.pdf",
])
def test_valid_commands_are_not_flagged(cmd):
    assert errors(cmd) == []


@pytest.mark.parametrize("cmd,fragment", [
    ("samtools sort -o out.bam", "needs an input"),                 # nothing piped in
    ("echo hi && samtools view -b -o out.bam", "needs an input"),   # && is not a pipe
    ("busco -i asm.fa -m genome", "lineage"),
    ("busco -l eukaryota_odb10 -m genome", "-i/--in"),
    ("gatk FilterMutectCalls -V m.vcf.gz -O f.vcf.gz", "-R/--reference"),
    ("gatk HaplotypeCaller -I a.bam -O a.vcf.gz", "-R/--reference"),
    ("samtools frobnicate a.bam", "unknown samtools subcommand"),
])
def test_real_mistakes_are_still_flagged(cmd, fragment):
    assert any(fragment in e for e in errors(cmd))
