"""Every planning prompt declares input files that match what it asks for."""

from pathlib import Path

import yaml

from harness.prompt_inputs import context_for, describe_inputs

CORPUS = Path(__file__).resolve().parent.parent / "corpus"
PROMPTS = yaml.safe_load((CORPUS / "prompts.yaml").read_text())["prompts"]
INPUTS = yaml.safe_load((CORPUS / "prompt_inputs.yaml").read_text())["inputs"]


def test_every_prompt_has_an_entry_and_no_extras():
    assert {p["id"] for p in PROMPTS} == set(INPUTS)


def test_layout_matches_file_names():
    for pid, spec in INPUTS.items():
        files = spec["input_files"]
        r1 = [f for f in files if "_R1" in f]
        r2 = [f for f in files if "_R2" in f]
        if files and spec["paired_end"]:
            assert r1 and len(r1) == len(r2) == len(files) / 2, pid
        elif files:
            assert not r1 and not r2, pid


def test_file_names_do_not_leak_tools_or_the_old_fixed_pair():
    tools = {t.lower() for p in PROMPTS
             for ts in p.get("acceptable_tool_sets", []) for t in ts}
    for pid, spec in INPUTS.items():
        for f in spec["input_files"]:
            assert "HBR" not in f, pid
            assert not any(t in f.lower() for t in tools if len(t) > 3), (pid, f)


def test_single_end_prompts_are_single_end():
    for pid in ("adv_single_end_kallisto", "chipseq_single_end",
                "inf_smallrna_mirna", "inf_longread_variants"):
        assert INPUTS[pid]["paired_end"] is False


def test_accession_prompts_have_no_local_reads():
    for pid in ("rnaseq_geo", "inf_rnaseq_geo_full"):
        assert context_for({"id": pid})["input_files"] == []


def test_differential_binding_has_three_replicates_per_condition():
    files = context_for({"id": "inf_chipseq_diffbind"})["input_files"]
    assert sum("treated_chip" in f and "untreated" not in f for f in files) == 6
    assert sum("untreated_chip" in f for f in files) == 6


def test_unknown_prompt_gets_no_files_and_inline_block_wins():
    assert context_for({"id": "not_in_table"})["input_files"] == []
    ctx = context_for({"id": "inf_qc_only",
                       "inputs": {"input_files": ["a.fq.gz"], "paired_end": False}})
    assert ctx == {"input_files": ["a.fq.gz"], "paired_end": False,
                   "organism": "human", "genome_build": "GRCh38"}


def test_describe_inputs():
    assert "none" in describe_inputs({"input_files": []})
    assert "x_R1.fastq.gz, x_R2.fastq.gz" in describe_inputs(
        {"input_files": ["x_R1.fastq.gz", "x_R2.fastq.gz"]})
