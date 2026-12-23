"""The differential-expression step writes a script for the method the request names."""
import argparse
import asyncio

import pytest

from flowagent.core import fulfilment as ful
from flowagent.utils import generate_deseq2_script as gen


@pytest.mark.parametrize("request_text,method", [
    ("run DESeq2 differential expression between A and B", "deseq2"),
    ("find differentially expressed genes between A and B", "deseq2"),
    ("differential expression with limma-voom between A and B", "limma-voom"),
    ("differential expression with edgeR and limma voom", "limma-voom"),
    ("test for differential expression with edgeR", "edger"),
    ("compare DESeq2 and edgeR results", "deseq2"),
])
def test_method_follows_the_request(request_text, method):
    assert gen.requested_method(request_text) == method


def _prompt(text, **kw):
    return gen._build_llm_prompt(user_intent=text, quant_tx_ids=["t1.1"], gtf_tx_ids=["t1"], sample_header=["sample_id", "condition"],
                                 sample_rows=[["s1", "A"], ["s2", "B"]], txi_path="txi.rds", sample_sheet="s.tsv", out_csv="out.csv", **kw)


def test_prompt_asks_for_the_requested_method():
    system, user = _prompt("limma-voom with A as the reference", method="limma-voom")
    assert "limma-voom" in system and "do NOT use DESeq2" in user and "voom" in user and "'A'" in user
    system, user = _prompt("edgeR", method="edger")
    assert "edgeR" in system and "glmQLFit" in user
    system, user = _prompt("anything")
    assert "DESeq2" in system and "DESeqDataSetFromTximport" in user


@pytest.mark.parametrize("method,uses", [("deseq2", "DESeq("), ("limma-voom", "voom("), ("edger", "glmQLFit(")])
def test_template_uses_the_method_and_reports_it(method, uses):
    script = gen._fallback_r_script("txi.rds", "s.tsv", "out.csv", reference_phrase="A", method=method)
    assert uses in script and "Differential expression method:" in script and "relevel" in script
    if method != "deseq2":
        assert "DESeq" not in script and "log2FoldChange" in script and "padj" in script


def _generate(tmp_path, monkeypatch, request_text, reply):
    quant = tmp_path / "quant" / "s1"; quant.mkdir(parents=True, exist_ok=True)
    (quant / "abundance.tsv").write_text("target_id\tlength\nt1.1\t100\n")
    (tmp_path / "s.tsv").write_text("sample_id\tcondition\ns1\tA\ns2\tB\n")

    async def fake(_user, _system):
        return reply
    monkeypatch.setattr(gen, "_call_llm", fake)
    out = tmp_path / "run.R"
    args = argparse.Namespace(quant_dir=str(tmp_path / "quant"), sample_sheet=str(tmp_path / "s.tsv"), gtf=str(tmp_path / "none.gtf"),
                              txi="txi.rds", out_csv="out.csv", prompt=request_text, out=str(out), dry_run=False)
    assert asyncio.run(gen._main_async(args)) == 0
    return out.read_text()


def test_a_reply_using_another_method_is_replaced_by_the_template(tmp_path, monkeypatch):
    deseq = "library(DESeq2)\ntxi <- readRDS('txi.rds')\ndds <- DESeq(dds)\n# log2FoldChange padj voom\n"
    script = _generate(tmp_path, monkeypatch, "differential expression with limma-voom", deseq)
    assert "Deterministic fallback (limma-voom)" in script and "DESeq(" not in script


def test_a_reply_using_the_requested_method_is_kept(tmp_path, monkeypatch):
    voom = "library(limma)\ntxi <- readRDS('txi.rds')\nv <- voom(y)\nres <- data.frame(log2FoldChange=1, padj=1)\n"
    assert _generate(tmp_path, monkeypatch, "differential expression with limma-voom", voom) == voom
    deseq = "library(DESeq2)\ntxi <- readRDS('txi.rds')\ndds <- DESeq(dds)\n"
    assert _generate(tmp_path, monkeypatch, "differential expression between A and B", deseq) == deseq


def test_request_check_evidence_includes_a_script_the_command_ran(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "analyse.R").write_text("library(limma)\nfit <- lmFit(v)\n")
    steps = [{"name": "analyse", "command": "Rscript scripts/analyse.R", "outputs": []}]
    ev = ful.gather_evidence(steps, [{"step_name": "analyse", "status": "completed", "stdout": "", "stderr": ""}], tmp_path)
    assert "lmFit" in ev["small_files_named_in_commands"]["scripts/analyse.R"]
