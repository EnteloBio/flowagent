"""Assay-appropriate fidelity metrics for peak sets and variant calls."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness.fidelity_metrics import compare_peak_bed, compare_vcf  # noqa: E402
import bench_fidelity  # noqa: E402


def _bed(path, rows):
    path.write_text("".join(f"{c}\t{s}\t{e}\n" for c, s, e in rows))
    return path


def test_peak_precision_and_recall(tmp_path):
    ref = _bed(tmp_path / "ref.bed", [("chr1", i * 1000, i * 1000 + 200) for i in range(10)])
    cand = _bed(tmp_path / "cand.bed", [("chr1", i * 1000 + 10, i * 1000 + 210) for i in range(4)] + [("chr2", 5, 300)])
    m = compare_peak_bed(cand, ref, {"min_overlap": 0.5})
    assert m["n_matched"] == 4 and not m["degenerate"]
    assert m["precision"] == 4 / 5 and m["recall"] == 4 / 10
    assert math.isclose(m["jaccard_peak"], 4 / 11)


def test_degenerate_peak_set_has_no_precision(tmp_path):
    ref = _bed(tmp_path / "ref.bed", [("chr1", i * 1000, i * 1000 + 200) for i in range(500)])
    cand = _bed(tmp_path / "cand.bed", [("chr1", 0, 200)])
    m = compare_peak_bed(cand, ref, {})
    assert m["degenerate"] and math.isnan(m["precision"]) and m["recall"] == 1 / 500


def _vcf(path, rows):
    path.write_text("##fileformat=VCFv4.2\n#CHROM\tPOS\tID\tREF\tALT\n" + "".join(f"{c}\t{p}\t.\t{r}\t{a}\n" for c, p, r, a in rows))
    return path


def test_variants_scored_inside_confident_regions(tmp_path):
    truth = _vcf(tmp_path / "truth.vcf", [("chr20", 100, "A", "G"), ("chr20", 200, "C", "T"), ("chr20", 900, "G", "A"), ("chr20", 300, "AT", "A")])
    cand = _vcf(tmp_path / "cand.vcf", [("chr20", 100, "A", "G"), ("chr20", 250, "C", "G"), ("chr20", 5000, "T", "C"), ("chr20", 300, "AT", "A")])
    (tmp_path / "conf.bed").write_text("chr20\t50\t400\n")
    everywhere = compare_vcf(cand, truth, {"region": "chr20"})
    assert (everywhere["tp"], everywhere["fp"], everywhere["fn"]) == (2, 2, 2)
    m = compare_vcf(cand, truth, {"region": "chr20", "confident_bed": "conf.bed"})
    assert m["restricted_to_confident_regions"]
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1)          # calls at 5000 and truth at 900 lie outside
    assert (m["snv_tp"], m["snv_fp"], m["snv_fn"]) == (1, 1, 1)
    assert math.isclose(m["precision"], 2 / 3) and math.isclose(m["recall"], 2 / 3)


def test_bed_interval_ends_are_handled(tmp_path):
    truth = _vcf(tmp_path / "t.vcf", [("chr20", 50, "A", "G"), ("chr20", 51, "A", "G"), ("chr20", 400, "A", "G"), ("chr20", 401, "A", "G")])
    (tmp_path / "c.bed").write_text("chr20\t50\t400\n")       # covers 1-based 51..400
    m = compare_vcf(truth, truth, {"confident_bed": "c.bed"})
    assert m["n_reference"] == 2 and m["tp"] == 2


def test_autonomy_columns_come_from_the_manifest(tmp_path):
    assert bench_fidelity._autonomy(tmp_path) == {}
    prov = {"n_steps": 3, "n_model": 2, "n_builder": 1, "n_revised_by_model": 1, "n_recovered_by_model": 0,
            "steps": [{"name": "dl", "written_by": "builder"}, {"name": "align", "written_by": "model"}, {"name": "call", "written_by": "model"}]}
    (tmp_path / "workflow_manifest.json").write_text(json.dumps({"step_provenance": prov}))
    a = bench_fidelity._autonomy(tmp_path)
    assert a["n_steps_model"] == 2 and a["n_steps_builder"] == 1 and a["steps_model"] == "align;call" and a["steps_builder"] == "dl"
