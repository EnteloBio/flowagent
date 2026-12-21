"""A keyword-matched template binds the planner only when a tool is named."""

import logging

import pytest

from flowagent.core.llm import LLMInterface
from flowagent.core.tool_hint_flags import template_mode, tool_hint_mode


@pytest.fixture
def llm():
    obj = LLMInterface.__new__(LLMInterface)
    obj.logger = logging.getLogger("test")
    return obj


def test_named_tool_binds_template(llm):
    prompt = "Run RNA-seq quantification with kallisto on my paired fastq files"
    wf, _ = llm._detect_workflow_type(prompt)
    assert wf == "rna_seq_kallisto"
    assert llm._template_is_binding(prompt, wf) is True


def test_no_named_tool_is_advisory(llm, monkeypatch):
    monkeypatch.delenv("FLOWAGENT_TEMPLATE_MODE", raising=False)
    prompt = ("I have Oxford Nanopore long-read RNA-seq fastq files and want "
              "gene expression counts for differential expression")
    wf, _ = llm._detect_workflow_type(prompt)
    assert llm._template_is_binding(prompt, wf) is False


def test_generic_tools_do_not_bind(llm, monkeypatch):
    monkeypatch.delenv("FLOWAGENT_TEMPLATE_MODE", raising=False)
    assert llm._template_is_binding(
        "RNA-seq expression analysis with fastqc and multiqc reports",
        "rna_seq_kallisto") is False


def test_custom_never_binds(llm):
    assert llm._template_is_binding("align with STAR", "custom") is False


def test_strict_mode_restores_old_behaviour(llm, monkeypatch):
    monkeypatch.setenv("FLOWAGENT_TEMPLATE_MODE", "strict")
    assert template_mode() == "strict"
    assert llm._template_is_binding("RNA-seq expression analysis",
                                    "rna_seq_kallisto") is True


@pytest.mark.parametrize("val,mode", [
    (None, "auto"), ("true", "auto"), ("1", "auto"), ("auto", "auto"),
    ("strict", "strict"), ("allowlist", "strict"),
    ("false", "off"), ("0", "off"), ("off", "off"),
])
def test_tool_hint_mode(monkeypatch, val, mode):
    if val is None:
        monkeypatch.delenv("FLOWAGENT_TOOL_HINT", raising=False)
    else:
        monkeypatch.setenv("FLOWAGENT_TOOL_HINT", val)
    assert tool_hint_mode() == mode


def test_template_mode_values(monkeypatch):
    from flowagent.core.tool_hint_flags import template_mode
    monkeypatch.delenv("FLOWAGENT_TEMPLATE_MODE", raising=False)
    assert template_mode() == "open"          # default: no recipe unless a tool is named
    for val, mode in [("open", "open"), ("auto", "auto"), ("advisory", "auto"),
                      ("strict", "strict"), ("legacy", "strict"),
                      ("nonsense", "open")]:
        monkeypatch.setenv("FLOWAGENT_TEMPLATE_MODE", val)
        assert template_mode() == mode


def test_reference_falls_back_to_accession_organism(llm):
    # Named assembly wins; otherwise the organism recorded for the accession.
    assert llm._reference_genome_for("quantify against mm10", "Homo sapiens")["assembly"] == "GRCm38"
    assert llm._reference_genome_for("run kallisto on GSE1", "Homo sapiens")["assembly"] == "GRCh38"
    assert llm._reference_genome_for("run kallisto on GSE1", "Mus musculus; Homo sapiens")["assembly"] == "GRCm39"
    assert llm._reference_genome_for("run kallisto on GSE1", "Zea mays") is None
    assert llm._reference_genome_for("run kallisto on GSE1", None) is None
