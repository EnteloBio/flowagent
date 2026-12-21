"""A tool counts as available only if it actually runs and is the right program."""
import os
import stat
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness import fault_inject as fi  # noqa: E402


def _fake(tmp_path, name, script):
    exe = tmp_path / name
    exe.write_text("#!/bin/sh\n" + script + "\n"); exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return exe


def test_missing_broken_and_impostor_tools_are_not_usable(tmp_path, monkeypatch):
    _fake(tmp_path, "samtools", "exit 127")                                  # cannot load its libraries
    _fake(tmp_path, "fastqc", "echo 'usage: fastqc [-h] [-v] [--outdir OUTDIR]'; exit 0")   # a release without the -o option the faults use
    _fake(tmp_path, "bcftools", "echo 'bcftools 1.20'; exit 0")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + "/usr/bin:/bin")
    fi.tool_usable.cache_clear()
    try:
        assert not fi.tool_usable("samtools")
        assert not fi.tool_usable("fastqc")
        assert fi.tool_usable("bcftools")
        assert not fi.tool_usable("no_such_tool_anywhere")
    finally:
        fi.tool_usable.cache_clear()
