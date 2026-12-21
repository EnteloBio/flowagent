"""GEO requests: raw reads vs deposited files, and a real reference for STAR."""

import asyncio
import logging

import pytest

from flowagent.core.llm import LLMInterface


@pytest.fixture
def llm(monkeypatch):
    obj = LLMInterface.__new__(LLMInterface)   # no provider or key needed
    obj.logger = logging.getLogger("test")

    async def _passthrough(genome):
        return genome

    async def _sheet(acc, prompt):
        return {"name": "build_sample_sheet", "command": "true",
                "parameters": {}, "dependencies": ["download_geo_metadata"],
                "outputs": ["sample_conditions.tsv"], "description": "",
                "profile_name": "minimal"}

    monkeypatch.setattr(obj, "_validate_genome_urls", _passthrough)
    monkeypatch.setattr(obj, "_build_sample_sheet_step", _sheet)
    return obj


def _names(plan):
    return [s["name"] for s in plan["steps"]]


REPRODUCE = ("Reproduce the gene-level expression matrix for GEO study GSE186412 "
             "starting from the public SRA, going all the way to a per-gene count "
             "matrix suitable for differential expression.")


@pytest.mark.parametrize("prompt,raw", [
    (REPRODUCE, True),
    ("Download GSE186412 and align with STAR to get a count matrix", True),
    ("Download the count matrix for GSE186412", False),
    ("Get the processed supplementary files for GSE186412", False),
    ("Download GSE186412 metadata", False),
    ("Download GSE186412, no raw FASTQ, just the count matrix", False),
])
def test_raw_reads_or_deposited_files(llm, prompt, raw):
    plan = asyncio.run(llm._create_geo_download_workflow("GSE186412", prompt, {}))
    assert ("download_fastq_files" in _names(plan)) is raw
    assert ("download_supplementary_files" in _names(plan)) is not raw


def _star_plan(llm, prompt, file_info):
    async def go():
        plan = await llm._create_geo_download_workflow("GSE186412", prompt, file_info)
        return await llm._add_analysis_steps_to_geo_workflow(plan, prompt, file_info)
    return asyncio.run(go())


def test_star_plan_uses_accession_organism_and_is_connected(llm, monkeypatch):
    monkeypatch.setattr(llm, "_detect_workflow_type",
                        lambda p: ("rna_seq_star", llm.WORKFLOW_TYPES["rna_seq_star"]))
    plan = _star_plan(llm, REPRODUCE, {"geo_metadata": {"organism": "Mus musculus"}})
    steps = {s["name"]: s for s in plan["steps"]}
    assert "download_fastq_files" in steps and "download_supplementary_files" not in steps
    assert "Mus_musculus.GRCm39" in steps["download_reference"]["command"]
    assert "raw_data/reference/genome.fa" in steps["star_index"]["command"]
    assert "reference.fa " not in steps["star_index"]["command"]
    assert "download_reference" in steps["star_index"]["dependencies"]
    # every dependency names a real step, and everything hangs off one root
    for s in plan["steps"]:
        assert set(s["dependencies"]) <= set(steps), s["name"]
    roots = [s["name"] for s in plan["steps"] if not s["dependencies"]]
    assert roots == ["create_directories"]


def test_star_plan_without_any_reference_fails_at_planning(llm, monkeypatch):
    monkeypatch.setattr(llm, "_detect_workflow_type",
                        lambda p: ("rna_seq_star", llm.WORKFLOW_TYPES["rna_seq_star"]))
    with pytest.raises(ValueError, match="rna_seq_star"):
        _star_plan(llm, REPRODUCE, {"geo_metadata": {"organism": "Zea mays"}})
