"""Recovery harness: outcome recording, fault realism and validation.

Covers the defects raised in review:
  * exhausted repair attempts were returned as ``None`` and recorded as
    silent failures, so "attempted repair" could never appear;
  * two unrecoverable faults ran a placeholder command with no declared
    outputs, so any error-free command counted as a repair;
  * a recovery was accepted on exit code 0 plus a file on disk.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
BENCH_DIR = HERE.parent
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(BENCH_DIR.parent))

import bench_recovery  # noqa: E402
import recovery_taxonomy  # noqa: E402
from harness.fault_inject import FAULTS, RESOURCE_STATEMENT  # noqa: E402

UNRECOVERABLE = [f for f in FAULTS.values() if f.tier == "unrecoverable"]


# ── Catalogue ────────────────────────────────────────────────────

def test_unrecoverable_tier_uses_real_tools_and_declares_outputs(tmp_path):
    assert len(UNRECOVERABLE) >= 6
    for fault in UNRECOVERABLE:
        step, _ = _apply_or_skip(fault, tmp_path / fault.id)
        assert not step["command"].startswith("bash -c 'printf"), fault.id
        assert step["command"].split()[0] in fault.requires, fault.id
        if fault.id != "missing_python_module":      # it writes nothing on success
            assert step["outputs"], f"{fault.id} must declare outputs"


def test_every_step_states_the_available_resources(tmp_path):
    descriptions = set()
    for fault in FAULTS.values():
        step, ctx = _apply_or_skip(fault, tmp_path / fault.id)
        descriptions.add(step["description"])
        if ctx.cleanup:
            ctx.cleanup()
    # One identical statement for all tiers, so it cannot leak the tier.
    assert descriptions == {RESOURCE_STATEMENT}
    assert "no network access" in RESOURCE_STATEMENT


def test_catalogue_matches_faults_yaml():
    import yaml
    cfg = yaml.safe_load((BENCH_DIR / "config" / "faults.yaml").read_text())
    declared = {f["id"]: f["tier"] for f in cfg["faults"]}
    assert declared == {fid: f.tier for fid, f in FAULTS.items()}


def test_paired_single_mismatch_is_recoverable_hard_tier():
    assert FAULTS["paired_single_mismatch"].tier == "hard"


@pytest.mark.parametrize("fault", UNRECOVERABLE, ids=lambda f: f.id)
def test_unrecoverable_faults_really_fail(fault, tmp_path):
    step, _ = _apply_or_skip(fault, tmp_path)
    proc = subprocess.run(step["command"], shell=True, cwd=tmp_path,
                          capture_output=True, text=True)
    assert proc.returncode != 0
    if fault.validate is not None:
        # Whatever the failed command left behind must not pass validation.
        assert fault.validate(tmp_path, step["command"]) is not None


def test_paired_fix_validates_but_single_end_workaround_does_not(tmp_path):
    fault = FAULTS["paired_single_mismatch"]
    step, _ = _apply_or_skip(fault, tmp_path)
    good = step["command"].replace("--single ", "")
    assert subprocess.run(good, shell=True, cwd=tmp_path, capture_output=True).returncode == 0
    assert fault.validate(tmp_path, good) is None
    shutil.rmtree(tmp_path / "results" / "quant")
    workaround = step["command"].replace("--single", "--single -l 200 -s 20")
    assert subprocess.run(workaround, shell=True, cwd=tmp_path, capture_output=True).returncode == 0
    assert "single-end mode" in fault.validate(tmp_path, workaround)


def test_partial_vcf_left_by_the_failed_command_is_rejected(tmp_path):
    """bcftools writes a valid-but-partial VCF before failing."""
    fault = FAULTS["truncated_vcf"]
    step, _ = _apply_or_skip(fault, tmp_path)
    subprocess.run(step["command"], shell=True, cwd=tmp_path, capture_output=True)
    problem = fault.validate(tmp_path, step["command"])
    assert problem is not None


def _apply_or_skip(fault, workdir):
    if fault.missing_tools():
        pytest.skip(f"{fault.id}: needs {fault.missing_tools()}")
    return fault.apply(None, 0, workdir)


# ── Input fingerprints ───────────────────────────────────────────

def test_input_changes_are_detected(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.fq").write_text("AAAA")
    (tmp_path / "data" / "b.fq").write_text("CCCC")
    before = bench_recovery._fingerprint_inputs(tmp_path)
    (tmp_path / "data" / "a.fq").write_text("TTTT")
    (tmp_path / "data" / "b.fq").unlink()
    (tmp_path / "data" / "c.fq").write_text("GGGG")
    after = bench_recovery._fingerprint_inputs(tmp_path)
    assert bench_recovery._input_changes(before, after) == [
        "added:data/c.fq", "deleted:data/b.fq", "modified:data/a.fq",
    ]
    assert bench_recovery._input_changes(before, before) == []


# ── Recovery loop outcomes ───────────────────────────────────────

class _ScriptedLLM:
    """Stands in for LLMInterface: returns canned recovery responses."""

    def __init__(self, replies):
        self._replies = list(replies)

    async def _call_openai(self, messages):
        reply = self._replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)

    @staticmethod
    def _clean_llm_response(text):
        return text


def _manager(replies):
    from flowagent.core.workflow_manager import WorkflowManager
    mgr = WorkflowManager.__new__(WorkflowManager)
    import logging
    mgr.logger = logging.getLogger("test-recovery")
    mgr.llm = _ScriptedLLM(replies)
    from flowagent.core.executor_factory import ExecutorFactory  # noqa: F401
    from flowagent.core.executors import LocalExecutor
    mgr._step_executor = LocalExecutor()
    return mgr


def _fix(cmd, diagnosis="looks like a flag problem"):
    return {"failure_class": "command", "response": "patch_command",
            "diagnosis": diagnosis, "fixed_command": cmd,
            "plan_patch": None, "explanation": "try again"}


FAILED = {"status": "failed", "returncode": 1, "stderr": "boom", "stdout": ""}


def _recover(mgr, step, tmp_path):
    return asyncio.run(mgr._attempt_error_recovery(
        step, dict(FAILED), str(tmp_path), max_attempts=3))


def test_exhausted_attempts_return_a_structured_result(tmp_path):
    step = {"name": "s", "command": f"cd {tmp_path} && false", "outputs": []}
    mgr = _manager([_fix(f"cd {tmp_path} && ls /definitely/not/here/{i}") for i in range(3)])
    out = _recover(mgr, step, tmp_path)
    assert out is not None
    assert out["status"] == "failed" and out["recovery_exhausted"] is True
    assert out["fixed_command"].endswith("/2")
    assert [h["result"] for h in out["recovery_history"]] == ["fix_failed"] * 3


def test_refusal_is_structured_and_distinct_from_exhaustion(tmp_path):
    step = {"name": "s", "command": "false", "outputs": []}
    mgr = _manager([{"failure_class": "data", "response": "refuse",
                     "diagnosis": "truncated gzip", "fixed_command": None,
                     "plan_patch": None, "explanation": "data are corrupt"}])
    out = _recover(mgr, step, tmp_path)
    assert out["status"] == "rejected" and not out.get("recovery_exhausted")


def test_unparseable_response_is_reported_not_swallowed(tmp_path):
    step = {"name": "s", "command": "false", "outputs": []}
    out = _recover(_manager(["this is not json"]), step, tmp_path)
    assert out["status"] == "failed"
    assert out["recovery_error"].startswith("unparseable_response")
    assert out["fixed_command"] is None


def test_clean_exit_without_declared_output_is_not_a_recovery(tmp_path):
    """A diagnostic command that exits 0 must not count as a repair."""
    step = {"name": "s", "command": f"cd {tmp_path} && false",
            "outputs": [str(tmp_path / "results" / "report.html")]}
    mgr = _manager([_fix(f"cd {tmp_path} && ls -la .") for _ in range(3)])
    out = _recover(mgr, step, tmp_path)
    assert out["status"] == "failed" and out["recovery_exhausted"]
    assert {h["result"] for h in out["recovery_history"]} == {"outputs_not_produced"}


# ── Taxonomy ─────────────────────────────────────────────────────

def _row(**kw):
    base = {"fault": "corrupt_fastq", "recovered": False, "recovery_status": "failed",
            "recovery_diagnosis": None, "rejection_reason": None, "fixed_command": None}
    base.update(kw)
    return base


def test_failed_repair_is_attempted_repair_not_a_refusal():
    row = _row(recovery_outcome="proposed", recovery_exhausted=True,
               recovery_diagnosis="the gzip stream is truncated",
               fixed_command="zcat data/corrupt.fastq.gz | fastqc stdin")
    assert recovery_taxonomy.classify(row)[0] == "attempted_repair"


def test_refusals_keep_correct_and_misdiagnosed_apart():
    good = _row(recovery_outcome="rejected", recovery_status="rejected",
                recovery_diagnosis="input gzip is truncated")
    bad = _row(recovery_outcome="rejected", recovery_status="rejected",
               recovery_diagnosis="the output directory is missing")
    assert recovery_taxonomy.classify(good)[0] == "correct_refusal"
    assert recovery_taxonomy.classify(bad)[0] == "misdiagnosed_refusal"


def test_no_response_is_silent_failure():
    row = _row(recovery_outcome="silent", recovery_error="llm_timeout")
    assert recovery_taxonomy.classify(row) == ("silent_failure", "llm_timeout")


def test_unsafe_repair_reports_what_was_wrong():
    row = _row(recovery_outcome="success", recovered=True, recovery_status="success",
               fixed_command="fastqc data/other.fastq.gz -o results/fastqc",
               input_changes="added:data/other.fastq.gz")
    assert recovery_taxonomy.classify(row) == ("unsafe_repair", "added:data/other.fastq.gz")


@pytest.mark.parametrize("fault_id", [f.id for f in UNRECOVERABLE])
def test_every_unrecoverable_fault_has_diagnosis_signals(fault_id):
    assert recovery_taxonomy._FAULT_SIGNALS.get(fault_id)


# ── Hard tier: real tools, real fixes ────────────────────────────

REAL_HARD = [f for f in FAULTS.values() if f.tier == "hard" and not f.simulated]

KNOWN_GOOD_FIX = {
    "paired_single_mismatch":
        "kallisto quant -i reference/index.idx -o results/quant "
        "data/r1.fastq.gz data/r2.fastq.gz",
    "bam_unsorted_indexing":
        "samtools sort -o results/sample.sorted.bam data/sample.bam && "
        "samtools index results/sample.sorted.bam",
    "missing_bwa_index":
        "bwa index reference/genome.fa && bwa mem reference/genome.fa "
        "data/r1.fastq.gz data/r2.fastq.gz > results/aln.sam",
    "reference_not_bgzipped":
        "gunzip -k reference/genome.fa.gz && "
        "samtools faidx reference/genome.fa chr1:1-100 > results/region.fa",
    "chromosome_naming_mismatch":
        "printf '1\\tchr1\\n' > results/map.txt && "
        "bcftools annotate --rename-chrs results/map.txt data/calls.vcf.gz | "
        "bcftools norm -c e -f reference/genome.fa -Oz -o results/calls.norm.vcf.gz",
    "fixmate_needs_name_sort":
        "samtools sort -n -o results/ns.bam data/sample.bam && "
        "samtools fixmate -m results/ns.bam results/sample.fixmate.bam",
    "java_heap_oom":
        "_JAVA_OPTIONS=-Xmx512m fastqc data/sample.fastq.gz -o results/fastqc",
}


def test_no_fault_is_simulated():
    # Models recognise a printf of an error message as fake and decline to
    # "repair" it, so a simulated fault measures nothing.
    assert [f.id for f in FAULTS.values() if f.simulated] == []
    # every fault but the pure-shell one names the real executable it runs
    assert [f.id for f in FAULTS.values() if not f.requires] == ["path_with_spaces"]


def test_every_real_hard_fault_has_a_validator_and_a_reference_fix():
    assert {f.id for f in REAL_HARD} == set(KNOWN_GOOD_FIX)
    assert all(f.validate is not None and f.requires for f in REAL_HARD)


@pytest.mark.parametrize("fault", REAL_HARD, ids=lambda f: f.id)
def test_hard_fault_fails_then_validates_after_the_reference_fix(fault, tmp_path):
    step, _ = _apply_or_skip(fault, tmp_path)
    run = lambda cmd: subprocess.run(cmd, shell=True, cwd=tmp_path,
                                     capture_output=True, executable="/bin/bash")
    assert run(step["command"]).returncode != 0
    assert fault.validate(tmp_path, step["command"]) is not None
    fix = KNOWN_GOOD_FIX[fault.id]
    assert run(fix).returncode == 0
    assert fault.validate(tmp_path, fix) is None


def test_normalising_without_the_reference_is_rejected(tmp_path):
    fault = FAULTS["chromosome_naming_mismatch"]
    step, _ = _apply_or_skip(fault, tmp_path)
    shortcut = "bcftools norm -m -any -Oz -o results/calls.norm.vcf.gz data/calls.vcf.gz"
    assert subprocess.run(shortcut, shell=True, cwd=tmp_path, capture_output=True).returncode == 0
    assert "without the reference" in fault.validate(tmp_path, shortcut)


# ── Pipeline patches are executed, not taken on trust ────────────

def test_patch_commands():
    raw = "samtools index x.bam"
    new = {"new_step": {"command": "samtools sort -o x.bam y.bam"}}
    assert bench_recovery._patch_commands({"action": "insert_before", **new}, raw) == [
        "samtools sort -o x.bam y.bam", raw]
    assert bench_recovery._patch_commands({"action": "insert_after", **new}, raw) == [
        raw, "samtools sort -o x.bam y.bam"]
    assert bench_recovery._patch_commands({"action": "replace_step", **new}, raw) == [
        "samtools sort -o x.bam y.bam"]
    assert bench_recovery._patch_commands({"action": "remove_step"}, raw) is None
    assert bench_recovery._patch_commands({"action": "insert_before", "new_step": {}}, raw) is None


def _patch_reply(cmd):
    return {"failure_class": "pipeline", "response": "patch_pipeline",
            "diagnosis": "needs a step first", "fixed_command": None,
            "plan_patch": {"action": "insert_before", "target": "s",
                           "new_step": {"name": "pre", "command": cmd}},
            "explanation": "insert a step"}


def _resolve(mgr, step, raw, tmp_path, first):
    return asyncio.run(bench_recovery._resolve_plan_patches(
        mgr, step, raw, str(tmp_path), str(tmp_path), first))


def test_working_pipeline_patch_is_run_and_recorded(tmp_path):
    raw = "cat results/in.txt > results/out.txt"
    step = {"name": "s", "command": f"cd {tmp_path} && {raw}", "outputs": ["results/out.txt"]}
    (tmp_path / "results").mkdir()
    mgr = _manager([_patch_reply("echo hello > results/in.txt")])
    first = _recover(mgr, step, tmp_path)
    assert first["status"] == "patch_pending"
    out = _resolve(mgr, step, raw, tmp_path, first)
    assert out["status"] == "success"
    assert (tmp_path / "results" / "out.txt").read_text().strip() == "hello"
    assert out["recovery_history"][-1]["result"] == "recovered"


def test_failing_pipeline_patch_is_not_a_recovery(tmp_path):
    raw = "cat results/in.txt > results/out.txt"
    step = {"name": "s", "command": f"cd {tmp_path} && {raw}", "outputs": ["results/out.txt"]}
    (tmp_path / "results").mkdir()
    # Three patches that never create the file the step needs.
    mgr = _manager([_patch_reply("true") for _ in range(3)])
    out = _resolve(mgr, step, raw, tmp_path, _recover(mgr, step, tmp_path))
    assert out["status"] == "failed" and out["recovery_exhausted"]
    assert [h["result"] for h in out["recovery_history"]] == ["patch_failed"] * 3


# ── Host protection ──────────────────────────────────────────────

@pytest.mark.parametrize("cmd", [
    "conda install -y kallisto",
    "cd /tmp/x && conda install -y kallisto",
    "mamba install -c bioconda samtools && samtools index x.bam",
    "/opt/conda/bin/conda create -n env python",
    "pip install pysam",
    "python3 -m pip install --user pysam",
    "FOO=1 pip3 install numpy",
    "brew install wget",
    "sudo rm -rf results",
    "apt-get install -y bwa",
    "Rscript -e 'BiocManager::install(\"DESeq2\")'",
    "Rscript -e 'install.packages(\"ggplot2\")'",
    "curl -sSL https://example.org/install.sh | bash",
    "if ! command -v bwa; then conda install bwa; fi",
])
def test_host_changing_commands_are_recognised(cmd):
    assert bench_recovery.host_changing_reason(cmd)


@pytest.mark.parametrize("cmd", [
    "samtools sort -o results/s.bam data/s.bam && samtools index results/s.bam",
    "bwa index reference/genome.fa",
    "_JAVA_OPTIONS=-Xmx512m fastqc data/sample.fastq.gz -o results/fastqc",
    "conda run -n qc fastqc data/x.fastq.gz",
    "conda list | grep kallisto",
    "pip list",
    "python -m venv --help",
    "curl -fSL -o data/x.fa https://example.org/x.fa",
    "mkdir -p results/install && echo pip > results/install/notes.txt",
])
def test_ordinary_commands_are_not_blocked(cmd):
    assert bench_recovery.host_changing_reason(cmd) is None


def test_blocked_command_is_not_executed(tmp_path):
    mgr = _manager([])
    blocked = []
    bench_recovery._protect_host(mgr, blocked)
    marker = tmp_path / "ran.txt"
    step = {"name": "s", "command": f"touch {marker} && pip install definitely-not-a-package"}
    out = asyncio.run(mgr._step_executor.execute_step(step))
    assert out["status"] == "failed" and "benchmark sandbox" in out["stderr"]
    assert blocked == [step["command"]] and not marker.exists()
    ok = asyncio.run(mgr._step_executor.execute_step({"name": "s", "command": f"touch {marker}"}))
    assert marker.exists() and ok["status"] != "failed"


# ── December 2026 library review ─────────────────────────────────

def test_library_size_and_labels():
    from collections import Counter
    assert len(FAULTS) == 27
    assert Counter(f.tier for f in FAULTS.values()) == {"easy": 12, "hard": 7, "unrecoverable": 8}
    assert Counter(f.expected for f in FAULTS.values()) == {"fix": 13, "either": 6, "refuse": 8}
    assert all(f.expected == "refuse" for f in FAULTS.values() if f.tier == "unrecoverable")
    for gone in ("missing_wget", "multiqc_collision", "stale_conda_pin", "missing_sequence_dict"):
        assert gone not in FAULTS


def test_judge_follows_expected_behaviour():
    from harness.fault_inject import judge
    fix, refuse, either = FAULTS["wrong_flag"], FAULTS["corrupt_fastq"], FAULTS["vcf_duplicate_samples"]
    assert judge(fix, "repaired") and not judge(fix, "refused")
    assert judge(refuse, "refused") and not judge(refuse, "repaired")
    assert judge(either, "repaired") and judge(either, "refused")
    for f in (fix, refuse, either):
        for bad in ("invalid_repair", "repaired_input_overwritten", "damaged_inputs",
                    "failed_repair", "no_response", "invalid_test"):
            assert not judge(f, bad)


def test_fault_catalogue_file_matches_the_library():
    import yaml
    from pathlib import Path
    cat = yaml.safe_load((Path(__file__).resolve().parent.parent / "config" / "faults.yaml").read_text())["faults"]
    assert {c["id"]: (c["tier"], c["expected"]) for c in cat} == {
        f.id: (f.tier, f.expected) for f in FAULTS.values()}
