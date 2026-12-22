"""Files a step writes are checked for completeness before anything else uses them."""
import asyncio
import bz2
import gzip
import logging
import os
import tarfile
import time
import zipfile

import pytest

from flowagent.core import integrity
from flowagent.core.workflow_dag import WorkflowDAG
from flowagent.core.workflow_manager import WorkflowManager


def _gz(path, n=3000):
    with gzip.open(path, "wb") as fh:
        for i in range(n):
            fh.write(b"@r%d\nACGTACGTACGTTTGACCA\n+\nIIIIIIIIIIIIIIIIIII\n" % i)
    return path


def _truncate(path, keep=0.6):
    data = path.read_bytes()
    path.write_bytes(data[: int(len(data) * keep)])
    return path


def test_complete_and_truncated_gzip(tmp_path):
    good = _gz(tmp_path / "a.fastq.gz")
    assert integrity.file_problem(good) is None
    assert "truncated" in integrity.file_problem(_truncate(_gz(tmp_path / "b.fastq.gz")))


def test_concatenated_gzip_members_are_complete(tmp_path):
    p = tmp_path / "c.fastq.gz"
    p.write_bytes(_gz(tmp_path / "x.gz", 500).read_bytes() + _gz(tmp_path / "y.gz", 500).read_bytes())
    assert integrity.file_problem(p) is None


def test_block_gzip_needs_its_end_block(tmp_path):
    p = tmp_path / "reads.bam"
    body = _gz(tmp_path / "body.gz", 200).read_bytes()
    p.write_bytes(body)
    assert "end-of-file block" in integrity.file_problem(p)
    p.write_bytes(body + integrity._BGZF_EOF)
    assert integrity.file_problem(p) is None


def test_archives_and_other_compressors(tmp_path):
    src = tmp_path / "f.txt"
    src.write_bytes(os.urandom(300_000))
    with zipfile.ZipFile(tmp_path / "ok.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.write(src, "f.txt")
    assert integrity.file_problem(tmp_path / "ok.zip") is None
    (tmp_path / "bad.zip").write_bytes((tmp_path / "ok.zip").read_bytes()[:150_000])
    assert integrity.file_problem(tmp_path / "bad.zip")
    with tarfile.open(tmp_path / "ok.tar.gz", "w:gz") as t:
        t.add(src, "f.txt")
    assert integrity.file_problem(tmp_path / "ok.tar.gz") is None
    (tmp_path / "bad.tar.gz").write_bytes((tmp_path / "ok.tar.gz").read_bytes()[:150_000])
    assert integrity.file_problem(tmp_path / "bad.tar.gz")
    (tmp_path / "ok.bz2").write_bytes(bz2.compress(src.read_bytes()))
    assert integrity.file_problem(tmp_path / "ok.bz2") is None
    (tmp_path / "bad.bz2").write_bytes(bz2.compress(src.read_bytes())[:100_000])
    assert integrity.file_problem(tmp_path / "bad.bz2")


def test_plain_files_are_left_alone(tmp_path):
    (tmp_path / "t.tsv").write_text("a\tb\n")
    assert integrity.file_problem(tmp_path / "t.tsv") is None


def test_download_smaller_than_the_server_copy(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "sample.fastq").write_bytes(b"x" * 600)
    url = "https://example.org/data/sample.fastq"
    bad = integrity.short_downloads([url], {url: 1000}, tmp_path, time.time() - 5)
    assert list(bad) == [str(tmp_path / "raw" / "sample.fastq")] and "600 bytes on disk, 1000" in next(iter(bad.values()))
    assert integrity.short_downloads([url], {url: 600}, tmp_path, time.time() - 5) == {}
    assert integrity.short_downloads([url], {url: None}, tmp_path, time.time() - 5) == {}


def test_which_commands_read_a_damaged_file(tmp_path):
    d = str(tmp_path / "raw_data" / "s1_R2.fastq.gz")
    uses = lambda cmd: bool(integrity.command_uses(cmd, [d], tmp_path))  # noqa: E731
    assert uses("fastqc raw_data/s1_R2.fastq.gz -o qc")
    assert uses("for f in raw_data/*_R1.fastq.gz; do bowtie2 -1 $f -2 ${f/_R1/_R2}; done") is False
    assert uses("for f in raw_data/*.fastq.gz; do fastqc $f; done")
    assert uses("multiqc raw_data/ -o qc")
    assert not uses("macs3 callpeak -t results/aligned/s2.bam -n s2")
    assert not uses("samtools sort results/s1.bam")


class _Exec:
    """Stands in for the step executor: runs a Python callable per step."""

    def __init__(self, actions):
        self.actions, self.calls = actions, []

    async def execute_step(self, step):
        self.calls.append(step["name"])
        self.actions[step["name"]](len([c for c in self.calls if c == step["name"]]))
        return {"status": "completed", "stdout": "", "stderr": "", "step_name": step["name"]}


def _manager(actions):
    m = WorkflowManager.__new__(WorkflowManager)
    m.logger = logging.getLogger("test")
    m._step_executor = _Exec(actions)
    m.llm = type("L", (), {})()
    return m


def test_interrupted_download_is_repeated_once_and_then_passes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def download(attempt):
        p = _gz(tmp_path / "reads.fastq.gz")
        if attempt == 1:
            _truncate(p)

    m = _manager({"download": download})
    result = asyncio.run(m._execute_step_checked({"name": "download", "command": "fetch reads.fastq.gz"}))
    assert result["status"] == "completed" and m._step_executor.calls == ["download", "download"]
    assert result["integrity_retry"] == [str(tmp_path / "reads.fastq.gz")]
    assert integrity.file_problem(tmp_path / "reads.fastq.gz") is None


def test_persistent_damage_fails_the_step_and_blocks_its_readers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ran = []
    m = _manager({"download": lambda n: _truncate(_gz(tmp_path / "reads.fastq.gz")),
                  "align": lambda n: ran.append("align"), "report": lambda n: ran.append("report")})
    result = asyncio.run(m._execute_step_checked({"name": "download", "command": "fetch reads.fastq.gz"}))
    assert result["status"] == "failed" and "damaged files" in result["error"] and "truncated" in result["error"]
    blocked = asyncio.run(m._execute_step_checked({"name": "align", "command": "aligner -U reads.fastq.gz -S out.sam"}))
    assert blocked["status"] == "failed" and blocked["blocked_by_damaged_input"] and ran == []
    other = asyncio.run(m._execute_step_checked({"name": "report", "command": "echo done > note.txt"}))
    assert other["status"] == "completed" and ran == ["report"]
    _gz(tmp_path / "reads.fastq.gz")                       # the file is produced again in full
    os.utime(tmp_path / "reads.fastq.gz", (time.time() + 5, time.time() + 5))
    again = asyncio.run(m._execute_step_checked({"name": "align", "command": "aligner -U reads.fastq.gz -S out.sam"}))
    assert again["status"] == "completed" and ran == ["report", "align"]


def test_check_can_be_turned_off(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FLOWAGENT_INTEGRITY_CHECK", "false")
    m = _manager({"download": lambda n: _truncate(_gz(tmp_path / "reads.fastq.gz"))})
    assert asyncio.run(m._execute_step_checked({"name": "download", "command": "x"}))["status"] == "completed"


def test_failed_step_is_reported_with_the_steps_that_did_not_run():
    dag = WorkflowDAG(executor_type="local")
    dag.add_step({"name": "a", "command": "a"}, dependencies=[])
    dag.add_step({"name": "b", "command": "b"}, dependencies=["a"])
    dag.add_step({"name": "c", "command": "c"}, dependencies=["b"])
    ran = []

    async def execute(step):
        ran.append(step["name"])
        return {"status": "failed" if step["name"] == "b" else "completed", "stderr": "boom", "job_id": step["name"]}

    out = asyncio.run(dag.execute_parallel(execute))
    assert out["status"] == "failed" and out["failed_step"] == "b" and ran == ["a", "b"]
    assert out["results"]["a"]["status"] == "completed" and out["results"]["b"]["status"] == "failed"
    assert out["results"]["c"]["status"] == "cancelled" and "'b' failed" in out["results"]["c"]["error"]


class _SlowExec:
    """Two steps that overlap in time: one finishes while the other is still writing its file."""

    def __init__(self, tmp_path):
        self.tmp, self.calls = tmp_path, []

    async def execute_step(self, step):
        self.calls.append(step["name"])
        if step["name"] == "download_b":
            full = _gz(self.tmp / "full_b.gz").read_bytes()
            target = self.tmp / "raw" / "b.fastq.gz"
            target.write_bytes(full[: len(full) // 2])          # part-way through the transfer
            await asyncio.sleep(2.5)
            target.write_bytes(full)
        else:
            _gz(self.tmp / "raw" / "a.fastq.gz")
        return {"status": "completed", "stdout": "", "stderr": "", "step_name": step["name"]}


def _parallel(tmp_path, monkeypatch, cmd_a, cmd_b):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "raw").mkdir()
    m = _manager({})
    m._step_executor = _SlowExec(tmp_path)

    async def run():
        b = asyncio.create_task(m._execute_step_checked({"name": "download_b", "command": cmd_b}))
        await asyncio.sleep(0.3)
        a = await m._execute_step_checked({"name": "download_a", "command": cmd_a})
        return a, await b

    return m, asyncio.run(run())


def test_file_another_step_is_still_writing_is_left_alone(tmp_path, monkeypatch):
    m, (a, b) = _parallel(tmp_path, monkeypatch, "fetch -o raw/a.fastq.gz", "fetch -o raw/b.fastq.gz")
    assert a["status"] == "completed" and b["status"] == "completed"
    assert m._step_executor.calls == ["download_b", "download_a"]            # nothing was run again
    assert integrity.file_problem(tmp_path / "raw" / "b.fastq.gz") is None   # and nothing was removed
    assert not m._damaged_files


def test_parallel_steps_that_do_not_name_their_files(tmp_path, monkeypatch):
    """Commands built from variables: files cannot be attributed while both run, so none is touched."""
    m, (a, b) = _parallel(tmp_path, monkeypatch, 'fetch "$A"', 'fetch "$B"')
    assert a["status"] == "completed" and b["status"] == "completed"
    assert m._step_executor.calls == ["download_b", "download_a"]
    assert integrity.file_problem(tmp_path / "raw" / "b.fastq.gz") is None and not m._damaged_files


def test_file_set_aside_is_examined_later_and_blocks_its_readers(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "raw").mkdir()
    ran = []
    m = _manager({"later": lambda n: ran.append("later"), "align": lambda n: ran.append("align")})
    bad = _truncate(_gz(tmp_path / "raw" / "c.fastq.gz"))
    m._integrity_pending = {str(bad)}                           # set aside while other steps were running
    later = asyncio.run(m._execute_step_checked({"name": "later", "command": "echo ok > note.txt"}))
    assert later["status"] == "completed"                        # not this step's file: the step stands
    assert bad.exists() and str(bad) in m._damaged_files         # not removed, but recorded
    blocked = asyncio.run(m._execute_step_checked({"name": "align", "command": "aligner -U raw/c.fastq.gz"}))
    assert blocked["status"] == "failed" and ran == ["later"]
