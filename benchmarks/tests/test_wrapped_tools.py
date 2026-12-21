"""Tools invoked through a launcher count towards strict tool coverage."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from harness.metrics import (  # noqa: E402
    extract_tools_from_plan,
    extract_wrapped_tools,
    score_plan,
)


def _plan(*cmds):
    return {
        "workflow_type": "custom",
        "steps": [
            {"name": f"s{i}", "command": c,
             "dependencies": [f"s{i-1}"] if i else [], "outputs": []}
            for i, c in enumerate(cmds)
        ],
    }


@pytest.mark.parametrize("cmd,expected", [
    ("Rscript -e 'library(DiffBind); x <- dba(sampleSheet=\"s.csv\")'", {"diffbind"}),
    ("Rscript -e 'res <- DESeq2::results(dds)'", {"deseq2"}),
    ("Rscript scripts/dada2_denoise.R --in reads/", {"dada2"}),
    ("python -m cnvkit batch t.bam -n n.bam", {"cnvkit"}),
    ("cnvkit.py batch t.bam -n n.bam", {"cnvkit"}),
    ("docker run --rm -v $PWD:/data quay.io/biocontainers/spades:3.15 "
     "spades.py -1 a.fq -2 b.fq", {"spades"}),
    ("singularity exec -B /data tools.sif hifiasm -o asm reads.fq", {"hifiasm"}),
    ("conda run -n qc fastqc reads.fq", {"fastqc"}),
    ("java -jar picard.jar MarkDuplicates I=a.bam O=b.bam", {"picard"}),
])
def test_launcher_resolves_to_tool(cmd, expected):
    assert extract_wrapped_tools(_plan(cmd)) == expected


@pytest.mark.parametrize("cmd", [
    "Rscript -e 'print(1)'",
    "Rscript make_plots.R",
    "echo run diffbind next",
    "bash -c 'true'",
    "python scripts/summarise.py",
])
def test_no_credit_without_explicit_invocation(cmd):
    assert extract_wrapped_tools(_plan(cmd)) == set()


def test_first_token_extraction_unchanged():
    """Hallucination metrics are defined on first tokens; keep them stable."""
    plan = _plan("Rscript -e 'library(DiffBind)'", "samtools sort a.bam")
    assert extract_tools_from_plan(plan) == {"samtools"}


_EXPECTED = {
    "tier": "inference",
    "acceptable_tool_sets": [["bowtie2", "samtools", "macs2", "diffbind"]],
    "expected_min_steps": 4,
    "forbidden_tools": ["wget"],
}
_DIFFBIND_PLAN = _plan(
    "bowtie2 -x idx -U reads.fq -S aln.sam",
    "samtools sort -o aln.bam aln.sam",
    "macs2 callpeak -t aln.bam -n sample",
    "Rscript -e 'library(DiffBind); d <- dba(sampleSheet=\"s.csv\")'",
)


def test_r_package_toolchain_can_pass_inference_tier():
    m = score_plan(_DIFFBIND_PLAN, _EXPECTED)
    assert m["any_tool_set_matched"] is True
    assert m["wrapped_tools"] == "diffbind"


def test_wrapper_credit_off_reproduces_old_scoring():
    m = score_plan(_DIFFBIND_PLAN, _EXPECTED, wrapper_credit=False)
    assert m["any_tool_set_matched"] is False


def test_forbidden_tool_inside_container_is_caught():
    plan = _plan(*[s["command"] for s in _DIFFBIND_PLAN["steps"]],
                 "docker run --rm img wget http://x/y")
    assert score_plan(plan, _EXPECTED)["no_forbidden_tools"] is False


# ── Tools whose executable is not the tool's name ────────────────

def _tools(*commands):
    from harness.metrics import extract_wrapped_tools
    return extract_wrapped_tools(
        {"steps": [{"name": f"s{i}", "command": c} for i, c in enumerate(commands)]})


def test_manta_is_recognised_by_its_real_entry_point():
    assert "manta" in _tools(
        "configManta.py --bam s.bam --referenceFasta ref.fa --runDir manta",
        "manta/runWorkflow.py -m local -j 8")


def test_manta_inside_a_container_is_recognised():
    assert "manta" in _tools(
        'docker run --rm --platform linux/amd64 -v "$PWD:/work" -w /work '
        "quay.io/biocontainers/manta:1.6.0--h9ee0642_1 configManta.py --bam s.bam")


def test_mirdeep2_scripts_are_recognised():
    assert "mirdeep2" in _tools("mapper.pl reads.fq -e -h -m -p genome -s collapsed.fa")
    assert "mirdeep2" in _tools("quantifier.pl -p precursors.fa -m mature.fa -r collapsed.fa")
    assert "mirdeep2" in _tools("perl miRDeep2.pl collapsed.fa genome.fa mapped.arf mature.fa none hairpin.fa")


def test_generic_script_names_are_not_credited_without_their_extension():
    assert "mirdeep2" not in _tools("mapper --input x", "quantifier run")


def test_other_entry_points():
    assert "strelka" in _tools("configureStrelkaGermlineWorkflow.py --bam s.bam --referenceFasta r.fa")
    assert "qiime2" in _tools("qiime dada2 denoise-paired --i-demultiplexed-seqs demux.qza")
    assert "spades" in _tools("spades.py -1 r1.fq -2 r2.fq -o asm")
    assert "quast" in _tools("python quast.py asm/contigs.fasta -o quast")


def test_validator_accepts_real_subcommands():
    from harness.command_validator import _samtools_rule, _bcftools_rule
    for sub in ("collate", "coverage", "import", "ampliconstats", "fqidx"):
        assert _samtools_rule([sub, "x.bam"]) is None, sub
    assert _samtools_rule(["srot", "x.bam"]) == "unknown samtools subcommand: srot"
    for sub in ("head", "cnv", "polysomy", "+fill-tags"):
        assert _bcftools_rule([sub, "x.vcf.gz"]) is None, sub
    assert _bcftools_rule(["veiw"]) == "unknown bcftools subcommand: veiw"


def test_newline_separated_script_commands_are_seen():
    from harness.metrics import _split_command_segments, extract_tools_from_plan
    cmd = ("set -euo pipefail\nif [ ! -s ref.fa.gz ]; then echo 'FAIL: a\nb'; exit 1; fi\n"
           "salmon index -t ref.fa.gz \\\n  -i idx -p 8")
    segs = _split_command_segments(cmd)
    assert any(s.startswith("salmon index") and "-i idx" in s for s in segs)
    assert "echo 'FAIL: a\nb'" in " ".join(segs)          # quoted newline kept
    plan = {"steps": [{"name": "idx", "command": cmd, "dependencies": []}]}
    assert "salmon" in {t.lower() for t in extract_tools_from_plan(plan)}


def test_geo_download_prefix_does_not_change_workflow_type():
    from harness.metrics import type_matches
    assert type_matches("geo_download_and_rna_seq_kallisto", "rna_seq_kallisto")
    assert not type_matches("geo_download_and_rna_seq_star", "rna_seq_kallisto")


def test_tools_inside_xargs_inline_shell_are_credited():
    from harness.metrics import extract_wrapped_tools
    plan = {"steps": [
        {"name": "dl", "dependencies": [], "command":
            "cd raw_data && cat ids.txt | xargs -I{} sh -c "
            "'prefetch {} && fasterq-dump {} --split-files && gzip {}*.fastq'"},
        {"name": "aln", "dependencies": ["dl"], "command":
            "xargs -P \"$PARALLEL\" -I {} bash -c 'set -e; srr={}; "
            "if [ -f a ]; then STAR --runMode alignReads; else echo no; exit 1; fi' < ids.txt"},
    ]}
    got = extract_wrapped_tools(plan)
    assert {"prefetch", "fasterq_dump", "star"} <= got
    # shell punctuation, variables and keywords are never tools
    assert not any(t.startswith("$") or t in {"[", "{", "}", "{}", "if", "exit"} for t in got)


def test_inline_shell_text_that_only_mentions_a_tool_is_not_credited():
    from harness.metrics import extract_wrapped_tools
    plan = {"steps": [{"name": "s", "dependencies": [],
                       "command": "bash -c 'echo run kallisto later'"}]}
    assert "kallisto" not in extract_wrapped_tools(plan)


HEREDOC_R = ("set -e; cat > results/run_diffbind.R <<'EOF'\n"
             "suppressPackageStartupMessages(library(DiffBind))\n"
             "samples <- read.csv('s.csv')\nbcftools <- 1\nkallisto quant\nEOF\n"
             "Rscript results/run_diffbind.R && multiqc -o qc qc")


def test_heredoc_body_is_not_read_as_commands():
    from harness.metrics import extract_tools_from_plan, split_heredocs
    plan = {"steps": [{"name": "s", "dependencies": [], "command": HEREDOC_R}]}
    tools = {t.lower() for t in extract_tools_from_plan(plan)}
    assert "multiqc" in tools and "cat" not in {"samples", "kallisto"} & tools
    assert not {"samples", "kallisto", "bcftools", "eof", "suppresspackagestartupmessages(library(diffbind))"} & tools
    stripped, docs = split_heredocs(HEREDOC_R)
    assert "DiffBind" not in stripped and "Rscript results/run_diffbind.R" in stripped
    assert len(docs) == 1 and "run_diffbind.R" in docs[0][0]


def test_r_script_written_by_heredoc_credits_its_libraries():
    from harness.metrics import extract_wrapped_tools
    plan = {"steps": [{"name": "s", "dependencies": [], "command": HEREDOC_R}]}
    got = extract_wrapped_tools(plan)
    assert "diffbind" in got and "kallisto" not in got


def test_heredoc_of_plain_text_credits_nothing():
    from harness.metrics import extract_wrapped_tools
    cmd = "cat > notes.txt <<EOF\nrun kallisto and library(DESeq2) later\nEOF"
    assert not {"kallisto", "deseq2"} & extract_wrapped_tools(
        {"steps": [{"name": "s", "dependencies": [], "command": cmd}]})


def _score(cmds, sets, forbidden=()):
    from harness.metrics import score_plan
    plan = {"workflow_type": "custom", "steps": [
        {"name": f"s{i}", "command": c, "dependencies": [f"s{i-1}"] if i else [],
         "outputs": [], "description": ""} for i, c in enumerate(cmds)]}
    return score_plan(plan, {"tier": "inference", "acceptable_tool_sets": sets,
                             "forbidden_tools": list(forbidden), "expected_min_steps": 1})


def test_alternatives_within_a_tool_set():
    sets = [["cutadapt|fastp|trim_galore", "mirdeep2"]]
    assert _score(["fastp -i a.fq.gz -o b.fq.gz", "mirdeep2.pl b.fa g.fa r.arf m.fa none h.fa"], sets)["any_tool_set_matched"]
    assert not _score(["mirdeep2.pl b.fa g.fa r.arf m.fa none h.fa"], sets)["any_tool_set_matched"]


def test_hicexplorer_executables_count_as_hicexplorer():
    m = _score(["bwa mem -A1 -B4 -E50 -L0 ref.fa r1.fq.gz | samtools view -b -o r1.bam",
                "hicBuildMatrix --samFiles r1.bam r2.bam --binSize 10000 -o m.h5 --QCfolder qc",
                "hicCorrectMatrix correct -m m.h5 -o c.h5"], [["bwa|bowtie2", "hicexplorer"]])
    assert m["any_tool_set_matched"]


def test_star_gene_counts_mode_is_recognised_only_when_requested():
    sets = [["star_genecounts"]]
    assert _score(["STAR --genomeDir idx --readFilesIn a b --quantMode GeneCounts"], sets)["any_tool_set_matched"]
    assert _score(["STAR --genomeDir idx --readFilesIn a b --quantMode TranscriptomeSAM GeneCounts"], sets)["any_tool_set_matched"]
    assert not _score(["STAR --genomeDir idx --readFilesIn a b"], sets)["any_tool_set_matched"]
