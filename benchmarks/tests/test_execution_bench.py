"""Execution benchmark: scheduling, the sandbox guard and the output checks."""
import asyncio
import shutil
import sys
import tempfile
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench_execution as be  # noqa: E402
from harness import exec_data  # noqa: E402

CORPUS = yaml.safe_load((Path(be._HERE) / "corpus" / "exec_prompts.yaml").read_text())
STEPS = [{"name": "a", "command": "true"}, {"name": "b", "command": "true", "dependencies": ["a"]},
         {"name": "c", "command": "true", "dependencies": ["a"]}, {"name": "d", "command": "true", "dependencies": ["b", "c"]}]


def test_corpus_shape():
    ids = [p["id"] for p in CORPUS["prompts"]]
    assert len(ids) == len(set(ids)) == 10
    for p in CORPUS["prompts"]:
        assert p["needs"] and p["checks"] and p["reference"]
        assert "GSE" not in p["prompt"] and "download" not in p["prompt"].lower()   # must not take the fixed GEO route


def test_schedule_modes():
    assert be.schedule(STEPS) == ("dag", [[0], [1, 2], [3]])
    flat = [{k: v for k, v in s.items() if k != "dependencies"} for s in STEPS]
    assert be.schedule(flat) == ("listed_order", [[0], [1], [2], [3]])
    broken = [dict(STEPS[0]), {"name": "b", "command": "true", "dependencies": ["missing"]}]
    assert be.schedule(broken)[0] == "sequential_fallback"
    cyc = [{"name": "a", "command": "true", "dependencies": ["b"]}, {"name": "b", "command": "true", "dependencies": ["a"]}]
    assert be.schedule(cyc)[0] == "sequential_fallback"


def test_data_is_deterministic(tmp_path):
    a = exec_data.build(tmp_path / "a", ["rna", "transcriptome"]); b = exec_data.build(tmp_path / "b", ["rna", "transcriptome"])
    assert a == b
    assert (tmp_path / "a/data/ctrl_1_R1.fastq.gz").read_bytes()[10:] == (tmp_path / "b/data/ctrl_1_R1.fastq.gz").read_bytes()[10:]
    assert exec_data.snp_positions("sampleA") != exec_data.snp_positions("sampleB")


@pytest.mark.skipif(sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists(), reason="needs the macOS sandbox")
def test_sandbox_blocks_network_installs_and_outside_writes():
    be.SANDBOX_ROOT.mkdir(parents=True, exist_ok=True)
    box = Path(tempfile.mkdtemp(dir=str(be.SANDBOX_ROOT))); (box / ".home").mkdir(); (box / ".tmp").mkdir()
    outside = Path(tempfile.mkdtemp(dir=str(be.SANDBOX_ROOT)))
    try:
        run = lambda c: asyncio.run(be.run_step({"name": "s", "command": c}, box))
        assert run("echo hi > ok.txt")["returncode"] == 0 and (box / "ok.txt").exists()
        assert run(f"echo hi > {outside}/no.txt")["returncode"] != 0 and not (outside / "no.txt").exists()
        assert run("curl -s https://example.com")["blocked"] and run("conda install -y samtools")["blocked"]
        assert run("python3 -c \"import urllib.request as u; u.urlopen('https://example.com', timeout=5)\"")["returncode"] != 0
    finally:
        shutil.rmtree(box, ignore_errors=True); shutil.rmtree(outside, ignore_errors=True)


def test_checks_fail_on_an_empty_run(tmp_path):
    for entry in CORPUS["prompts"]:
        box = tmp_path / entry["id"]; facts = exec_data.build(box, entry["needs"])
        ok, detail = be.run_checks(box, entry, facts)
        assert not ok and all(d.startswith("FAIL") for d in detail), (entry["id"], detail)


@pytest.mark.skipif(sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists(), reason="needs the macOS sandbox")
def test_a_failed_step_stops_the_plan(tmp_path):
    (tmp_path / ".home").mkdir(); (tmp_path / ".tmp").mkdir()
    steps = [{"name": "a", "command": "true"}, {"name": "b", "command": "false"}, {"name": "c", "command": "touch never.txt"}]
    res = asyncio.run(be.execute_plan(steps, tmp_path))
    assert not res["exec_success"] and res["failed_step"] == "b" and res["steps_run"] == 2 and not (tmp_path / "never.txt").exists()
