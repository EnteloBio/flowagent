"""Interpretation benchmark: context, question file, instructions, judges.

Covers the defects raised in review: inputs cut to the first 24,000
characters, YAML-coerced answer options, different instructions per
evidence class, and a judge that was also a contestant.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(BENCH_DIR.parent))

import bench_interpretation as bi  # noqa: E402

QUESTIONS = yaml.safe_load(
    (BENCH_DIR / "config" / "interpretation_questions.yaml").read_text())["datasets"]


def _de_table(n=4000):
    rows = ["gene_id\tgene_symbol\tlog2FoldChange\tpadj"]
    for i in range(n):
        lfc = ((i % 41) - 20) / 4.0
        padj = "NA" if i % 97 == 0 else f"{(i % 200) / 1000:.4f}"
        rows.append(f"ENSG{i:08d}\tGENE{i}\t{lfc}\t{padj}")
    rows.append("ENSG99999999\tTOPUP\t12.5\t1e-30")
    rows.append("ENSG99999998\tTOPDOWN\t-11.0\t1e-25")
    rows.append("ENSG99999997\tNOISY\t15.0\t0.9")
    return "\n".join(rows) + "\n"


# ── Question file ────────────────────────────────────────────────

def test_shipped_question_file_is_valid():
    assert bi.validate_questions(QUESTIONS) == []


def test_question_counts_match_the_manuscript():
    every = [q for d in QUESTIONS for q in d["questions"]]
    qs = [q for q in every if q.get("difficulty", "standard") == "standard"]
    assert len(QUESTIONS) == 7 and len(qs) == 49
    assert sum(q["type"] == "mcq" for q in qs) == 40
    by_class = {c: sum(q["evidence_class"] == c for q in qs) for c in bi.EVIDENCE_CLASSES}
    assert by_class == {"data_required": 32, "internal_knowledge": 10, "calibrated_refusal": 7}


def test_hard_tier_counts():
    hard = [q for d in QUESTIONS for q in d["questions"] if q.get("difficulty") == "hard"]
    assert len(hard) == 43 and all(q["type"] == "mcq" for q in hard)
    assert all(list(q["choices"]) == list("ABCDE") for q in hard)
    by_class = {c: sum(q["evidence_class"] == c for q in hard) for c in bi.EVIDENCE_CLASSES}
    assert by_class == {"data_required": 36, "internal_knowledge": 0, "calibrated_refusal": 7}
    assert {d["id"]: sum(q.get("difficulty") == "hard" for q in d["questions"])
            for d in QUESTIONS} == {
        "gse52778_dex_de": 7, "gse60450_mammary_de": 6, "gse152418_covid_blood_de": 6,
        "encsr000euq_suz12_h1": 7, "gse32222_er_chip": 5, "gse74912_atac_immune": 6,
        "giab_na12878_chr20": 6}


def test_ratio_options_reach_the_model_as_written():
    q = next(q for d in QUESTIONS for q in d["questions"] if q["id"] == "giab_q02_indel_snp")
    assert [q["choices"][k] for k in "ABC"] == ["1:1", "1:7", "7:1"]
    prompt = bi._mcq_prompt(q, "ctx")
    assert "B) 1:7" in prompt and "67" not in prompt


def test_validation_catches_yaml_coercion():
    loaded = yaml.safe_load("choices:\n  A: 1:1\n  B: 1:7\n  C: 0.5\n  D: I cannot determine this.\n")
    assert loaded["choices"]["B"] == 67          # the trap itself
    ds = [{"questions": [{"id": "q", "type": "mcq", "evidence_class": "internal_knowledge",
                          "answer": "B", **loaded}]}]
    problems = bi.validate_questions(ds)
    assert sum("quote it in the YAML" in p for p in problems) == 3


def test_validation_catches_structural_errors():
    base = {"id": "q", "type": "mcq", "evidence_class": "data_required", "answer": "Z",
            "choices": {"A": "x", "B": "y"}}
    problems = bi.validate_questions([{"questions": [base, dict(base)]}])
    text = " ".join(problems)
    assert "duplicate question id" in text and "is not a choice" in text
    assert "cannot-determine option" in text


# ── Context ──────────────────────────────────────────────────────

def test_de_digest_reports_whole_table_statistics():
    text = _de_table()
    digest = bi._summarize_de_table(text)
    table = bi._parse_de_table(text)
    sig = [r for r in table["rows"] if r["padj"] is not None and r["padj"] < 0.05]
    assert f"padj < 0.05: {len(sig)} genes" in digest
    assert "largest |log2FoldChange| at padj < 0.05: 12.50 (TOPUP)" in digest
    up_block = digest.split("top 25 by positive")[1].split("top 25 by negative")[0]
    assert "TOPUP" in up_block and "NOISY" not in up_block      # not significant
    assert "NOISY" in digest.split("regardless of padj")[1]


def test_large_table_gets_digest_relevant_rows_and_spread_sample(tmp_path):
    f = tmp_path / "de.tsv"
    f.write_text(_de_table())
    questions = [{"question": "What is the sign of GENE3999 and GENE7?",
                  "choices": {"A": "TOPDOWN", "B": "none"}}]
    report = []
    ctx = bi._bundle_inputs({"de_table": f}, 6000, questions=questions, report=report)
    assert report[0]["mode"] == "digest" and report[0]["rows_total"] == 4003
    assert "[computed from the complete table]" in ctx
    named = ctx.split("[rows for genes named in this dataset's questions]")[1].split("[evenly")[0]
    assert "GENE3999\t" in named and "GENE7\t" in named and "TOPDOWN\t" in named
    sample = ctx.split("data rows;")[1]
    # The sample spans the file; the old behaviour showed only its head.
    assert "GENE0\t" in sample and any(f"GENE{i}\t" in sample for i in range(3900, 4000))


def test_small_file_is_shown_whole(tmp_path):
    f = tmp_path / "qc.txt"
    f.write_text("sample\treads\nA\t10\n")
    report = []
    ctx = bi._bundle_inputs({"qc": f}, 6000, report=report)
    assert report[0]["mode"] == "full" and "A\t10" in ctx
    assert report[0]["fraction_of_file_shown"] == 1.0


def test_head_mode_reproduces_the_old_truncation(tmp_path):
    f = tmp_path / "de.tsv"
    f.write_text(_de_table())
    report = []
    ctx = bi._bundle_inputs({"de_table": f}, 4000, mode="head", report=report)
    assert report[0]["mode"] == "head" and "[truncated;" in ctx
    assert "computed from the complete table" not in ctx and "TOPUP" not in ctx


def test_bed_and_vcf_digests():
    bed = "".join(f"chr{1 + i % 3}\t{i * 1000}\t{i * 1000 + 200 + i % 5}\n" for i in range(300))
    bed += "chrM\t1\t500\n"
    s = bi._summarize_bed_like(bed)
    assert "peak rows: 301" in s and "mitochondrial rows: 1 (0.33%)" in s and "chr1=100" in s
    vcf = "##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\n"
    vcf += "chr20\t1\t.\tA\tG\nchr20\t2\t.\tC\tT\nchr20\t3\t.\tA\tC\nchr20\t4\t.\tAT\tA\n"
    v = bi._summarize_vcf(vcf)
    assert "variant records: 4" in v and "indel fraction 25.0%" in v and "Ti/Tv: 2.00" in v


def test_every_shipped_dataset_builds_a_context_within_budget():
    for ds in QUESTIONS:
        paths = {k: BENCH_DIR / v for k, v in ds["inputs"].items()}
        if not all(p.exists() for p in paths.values()):
            pytest.skip("reference inputs not downloaded")
        report = []
        ctx = bi._bundle_inputs(paths, 48_000, questions=ds["questions"], report=report)
        assert len(ctx) < 60_000
        assert all(r["mode"] in ("digest", "full") for r in report)


# ── Instructions ─────────────────────────────────────────────────

def test_instructions_do_not_depend_on_evidence_class(monkeypatch):
    monkeypatch.setattr(bi, "INSTRUCTION_MODE", "uniform")
    prompts = {bi._system_prompt(c) for c in bi.EVIDENCE_CLASSES}
    assert len(prompts) == 1
    assert "do not refuse" not in next(iter(prompts)).lower()


def test_per_class_instructions_remain_available_for_reproduction(monkeypatch):
    monkeypatch.setattr(bi, "INSTRUCTION_MODE", "per_class")
    assert len({bi._system_prompt(c) for c in bi.EVIDENCE_CLASSES}) == 3


# ── Judges ───────────────────────────────────────────────────────

JUDGES = [{"id": "gpt-6.2-sol", "provider": "openai"},
          {"id": "claude-opus-5-5", "provider": "anthropic"},
          {"id": "gemini-4-carbon", "provider": "google"}]


@pytest.mark.parametrize("model,provider", [
    ("gpt-6.2-sol", "openai"), ("gpt-6-luna", "openai"),
    ("claude-haiku-5-5", "anthropic"), ("gemini-4-carbon", "google"),
])
def test_no_model_is_graded_by_itself_or_its_own_provider(model, provider):
    judges = bi.judges_for({"id": model, "provider": provider}, JUDGES)
    assert len(judges) == 2
    assert all(j["provider"] != provider and j["id"] != model for j in judges)


def test_default_judges_cover_three_providers():
    cfg = yaml.safe_load((BENCH_DIR / "config" / "models.yaml").read_text())["models"]
    by_id = {m["id"]: m for m in cfg}
    ids = bi.DEFAULT_JUDGES.split(",")
    assert {by_id[i]["provider"] for i in ids} == {"openai", "anthropic", "google"}
    assert all(by_id[i]["tier"] != "deprecated" for i in ids)


def test_open_ended_score_is_the_mean_over_judges_with_agreement():
    import asyncio
    q = {"question": "q", "rubric": "r", "reference_answer": "a", "evidence_class": "data_required"}
    out = asyncio.run(bi._score_open(q, "ctx", {"id": "m", "provider": "x"}, JUDGES[:2], mock=True))
    assert out["n_judges"] == 2 and out["judge_score"] == 50.0
    assert out["judge_spread"] == 0.0 and out["judges_agree_on_pass"] is True
    assert out["correct"] is False


# ── Reporting ────────────────────────────────────────────────────

def test_summary_by_evidence_class():
    rows = [
        {"model": "m", "evidence_class": "data_required", "question_type": "mcq", "correct": True, "is_refusal": False},
        {"model": "m", "evidence_class": "data_required", "question_type": "mcq", "correct": False, "is_refusal": True},
        {"model": "m", "evidence_class": "calibrated_refusal", "question_type": "mcq", "correct": True, "is_refusal": True},
        {"model": "m", "evidence_class": "data_required", "question_type": "mcq", "correct": False, "error": "boom"},
    ]
    out = {r["evidence_class"]: r for r in bi.summarise_by_evidence_class(rows)}
    assert out["data_required"]["n"] == 2 and out["data_required"]["accuracy"] == 0.5
    assert out["data_required"]["n_refusals"] == 1          # an unwarranted refusal
    assert out["calibrated_refusal"]["accuracy"] == 1.0


# ── Answer keys agree with the data ──────────────────────────────
#
# These keys can be computed from the reference inputs. Three of them were
# wrong or unanswerable when written from expectation rather than from the
# file, so they are now checked.

def _question(qid):
    return next(q for d in QUESTIONS for q in d["questions"] if q["id"] == qid)


def _reference(rel):
    path = BENCH_DIR / rel
    if not path.exists():
        pytest.skip(f"reference input not downloaded: {rel}")
    return bi._read_text_path(path)


def _de_rows(rel):
    table = bi._parse_de_table(_reference(rel))
    return [r for r in table["rows"] if r["padj"] is not None and r["lfc"] is not None]


@pytest.mark.parametrize("qid,rel,low,high", [
    ("gse52778_q04_n_sig", "references/gse52778_himes_DE.tsv", 300, 5000),
    ("gse60450_q04_n_sig", "references/gse60450_fu_DE.tsv", 1000, 10**9),
    ("gse152418_q04_n_sig", "references/gse152418_covid_blood_DE.tsv", 1000, 20000),
])
def test_significant_gene_count_keys(qid, rel, low, high):
    n_sig = sum(r["padj"] < 0.05 for r in _de_rows(rel))
    assert low <= n_sig <= high, (qid, n_sig)
    q = _question(qid)
    assert q["choices"][q["answer"]].lower().startswith(("thousands", "several hundred"))


def test_mammary_top20_padj_key():
    rows = sorted(_de_rows("references/gse60450_fu_DE.tsv"), key=lambda r: -abs(r["lfc"]))[:20]
    assert all(r["padj"] < 1e-5 for r in rows)
    assert not all(r["padj"] < 1e-10 for r in rows)      # the old, wrong option
    q = _question("gse60450_q06_padj_distribution")
    assert "1e-5" in q["choices"][q["answer"]]


def test_er_chip_chromosome_key():
    counts = {}
    for line in _reference("references/gse32222_er_canonical.bed").splitlines():
        if line and not line.startswith("#"):
            chrom = line.split("\t", 1)[0]
            counts[chrom] = counts.get(chrom, 0) + 1
    q = _question("gse32222_q06_chr_distribution")
    assert max(counts, key=counts.get) == q["choices"][q["answer"]] == "chr2"


@pytest.mark.parametrize("qid,rel", [
    ("gse52778_q01_top_up", "references/gse52778_himes_DE.tsv"),
    ("gse60450_q01_lineage_marker", "references/gse60450_fu_DE.tsv"),
    ("gse152418_q05_top_isg", "references/gse152418_covid_blood_DE.tsv"),
])
def test_top_gene_keys(qid, rel):
    by_symbol = {r["symbol"]: r for r in _de_rows(rel) if r["symbol"]}
    q = _question(qid)
    named = {k: by_symbol[v.split()[0]] for k, v in q["choices"].items()
             if v.split()[0] in by_symbol}
    significant = {k: r for k, r in named.items() if r["padj"] < 0.05}
    assert max(significant, key=lambda k: significant[k]["lfc"]) == q["answer"]
