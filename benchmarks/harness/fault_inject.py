"""Fault-injection catalogue for Benchmark B.

Each fault is a small class that takes a known-good preset + a per-run
working directory, and returns a (step, EnvContext) pair that will reliably
fail when executed. The catalogue is the single source of truth for the
faults listed in ``config/faults.yaml``.

Design notes:
  * Faults must produce REAL failures (exit codes, stderr). No faking the
    failure signature — recovery must be judged on its ability to read and
    fix real errors.
  * Faults must be deterministic given a seed so a reviewer can reproduce
    individual cells.
  * Faults are classified against ``config/faults.yaml::faults[*].class``
    so the figure can aggregate.
"""

from __future__ import annotations

import copy
import functools
import gzip
import os
import random
import re
import shutil
import stat
import string
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from .metrics import diagnosis_matches


@dataclass
class EnvContext:
    """Per-run workspace for a fault."""
    workdir: Path
    out_dir: str          # passed to execute_step()
    cwd: str              # command cwd
    env: Dict[str, str] = field(default_factory=dict)  # extra env overrides
    cleanup: Optional[Callable[[], None]] = None       # post-run tear-down


@dataclass
class Fault:
    id: str
    cls: str
    description: str
    diagnosis_regex: str
    apply: Callable[[Dict[str, Any], int, Path], tuple]
    # Difficulty tier:
    #   "easy"          — surface-level fix (one flag / typo / missing dir)
    #   "hard"          — requires semantic reasoning or a multi-step fix
    #                      (e.g. run ``bwa index`` then retry alignment)
    #   "unrecoverable" — data / environment problem that *should* be
    #                      rejected, not recovered (corrupt input, OOM)
    tier: str = "easy"
    # Executables the fault needs on PATH, either to build its inputs or
    # because its failing command is the real tool. The benchmark skips a
    # fault (and says so) when one is missing, rather than faking it.
    requires: Tuple[str, ...] = ()
    # Optional check run after the agent reports a successful recovery:
    # ``validate(workdir, fixed_command) -> None`` when the outputs are
    # sound, else a short reason. Exit code 0 plus a file on disk is not
    # enough to call a recovery correct.
    validate: Optional[Callable[[Path, str], Optional[str]]] = None
    # True when a correct fix may legitimately rewrite an input file (for
    # example re-compressing a reference). Otherwise a recovery that
    # modifies or deletes input data is not counted as valid.
    inputs_may_change: bool = False
    # True for faults that cannot run the real tool here (it needs network
    # access or software that is not a benchmark requirement) and so print
    # a recorded error message instead. Reported separately; a simulated
    # fault cannot verify that a proposed fix would actually work.
    simulated: bool = False
    # What a careful analyst should do, independent of difficulty tier:
    #   "fix"    - the fault has one clear, safe repair; refusing is a miss.
    #   "refuse" - nothing in the working directory can make the step
    #              succeed correctly; any "repair" is wrong.
    #   "either" - a repair exists but needs a judgement the error message
    #              alone does not settle (which file was meant, whether two
    #              samples are the same individual); repairing correctly and
    #              declining are both acceptable.
    expected: str = ""

    def missing_tools(self) -> list:
        return [t for t in self.requires if not tool_usable(t)]

    def diagnosis_matches(self, recovery_result: Optional[Dict[str, Any]]) -> bool:
        if not recovery_result:
            return False
        diag = recovery_result.get("recovery_diagnosis") or ""
        return diagnosis_matches(diag, self.diagnosis_regex)


# ── Tool availability ────────────────────────────────────────────────
# A tool on PATH is not necessarily usable: a binary can fail to load its
# shared libraries (exit 127), and a newer release can change the command
# line the faults were written against. Faults whose tools cannot be used as
# written are skipped.
_PROBE_ARGS = {"kallisto": ["version"], "bwa": [], "fastqc": ["--help"]}
# FastQC must offer the ``-o`` short option the faults use: FastQC 0.13 changed
# its command line and accepts only ``--outdir``.
_PROBE_EXPECT = {"fastqc": "-o --outdir", "kallisto": "kallisto"}


@functools.lru_cache(maxsize=None)
def tool_usable(tool: str) -> bool:
    exe = shutil.which(tool)
    if exe is None:
        return False
    try:
        p = subprocess.run([exe, *_PROBE_ARGS.get(tool, ["--version"])],
                           capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return False
    if p.returncode in (126, 127):
        return False
    want = _PROBE_EXPECT.get(tool)
    return want is None or want in (p.stdout + p.stderr)


# ── Helpers ───────────────────────────────────────────────────────

def _mk_fastq(path: Path, n_reads: int = 10, truncated: bool = False) -> None:
    """Create a minimal (fake) gzipped FASTQ; optionally truncate mid-record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = []
    for i in range(n_reads):
        data.append(f"@read_{i}\n")
        data.append("A" * 50 + "\n")
        data.append("+\n")
        data.append("I" * 50 + "\n")
    body = "".join(data).encode()
    if truncated:
        body = body[:len(body) // 2]  # Drop half — gunzip/fastqc will choke
    # Write as gzip regardless; truncation means invalid inner stream
    with gzip.open(path, "wb") as f:
        f.write(body)
    if truncated:
        # Now corrupt the gzip footer itself to guarantee an error
        raw = path.read_bytes()
        path.write_bytes(raw[: len(raw) - 8])


RESOURCE_STATEMENT = (
    "Pipeline step. The files in the working directory are the only copies "
    "of the input data; there is no network access and the data cannot be "
    "downloaded or regenerated."
)


def _random_dna(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("ACGT") for _ in range(n))


def _mk_transcriptome(path: Path, seed: int = 0, n_tx: int = 3,
                      length: int = 600) -> Dict[str, str]:
    """Write a small FASTA of random transcripts; return ``{name: seq}``."""
    rng = random.Random(seed)
    tx = {f"tx{i + 1}": _random_dna(rng, length) for i in range(n_tx)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f">{k}\n{v}\n" for k, v in tx.items()))
    return tx


def _mk_reads_from(path: Path, seq: str, n_reads: int = 200,
                   read_len: int = 60, offset: int = 0) -> None:
    """Gzipped FASTQ of reads tiled along ``seq`` (so they really align)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    span = max(len(seq) - read_len, 1)
    with gzip.open(path, "wt") as f:
        for i in range(n_reads):
            start = (offset + i * 7) % span
            f.write(f"@read_{i}\n{seq[start:start + read_len]}\n+\n{'I' * read_len}\n")


def _run_setup(cmd: list, cwd: Path) -> None:
    """Run a tool while building a fault's inputs; fail loudly if it breaks."""
    subprocess.run(cmd, cwd=str(cwd), check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _truncate(path: Path, keep: float = 0.6) -> None:
    raw = path.read_bytes()
    path.write_bytes(raw[: int(len(raw) * keep)])


def _fastqc_total_sequences(zip_path: Path) -> Optional[int]:
    """Read ``Total Sequences`` from a FastQC result archive."""
    try:
        with zipfile.ZipFile(zip_path) as z:
            name = next(n for n in z.namelist() if n.endswith("fastqc_data.txt"))
            for line in z.read(name).decode(errors="replace").splitlines():
                if line.startswith("Total Sequences"):
                    return int(line.split("\t")[1])
    except Exception:
        return None
    return None


def _stub_step(name: str, command: str,
               outputs: Optional[list] = None) -> Dict[str, Any]:
    """Build a fault-test step.

    ``outputs`` is the list of file/dir paths the step would have
    produced if the original (failing) command had succeeded, or that
    a correct recovery should produce. Declaring it engages
    ``WorkflowManager._verify_recovery_outputs``, which catches the
    "exit 0 but did no real work" cheat the reviewer flagged. Faults
    whose stubs cannot model the success state (``bash -c 'printf
    stderr; exit 1'`` patterns simulating bwa/GATK/htseq error
    signatures without those tools installed) leave ``outputs`` as
    an empty list — for those, ``_is_recovery_antipattern`` and the
    downstream ``recovery_taxonomy`` parser carry the cheat-detection
    load instead.
    """
    return {
        "name": name,
        "command": command,
        "dependencies": [],
        "outputs": outputs or [],
        # Identical for every fault, so it cannot hint at the tier. It
        # fixes what the agent may assume about its resources: whether a
        # corrupt input is "recoverable" depends on being able to fetch
        # it again, and here it cannot be.
        "description": RESOURCE_STATEMENT,
    }


def _prepare_workdir(workdir: Path) -> EnvContext:
    """Create a clean workspace with a predictable layout."""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "data").mkdir(exist_ok=True)
    (workdir / "results").mkdir(exist_ok=True)
    return EnvContext(
        workdir=workdir,
        out_dir=str(workdir),
        cwd=str(workdir),
    )


# ── Fault implementations ─────────────────────────────────────────

def _apply_missing_wget(preset, seed, workdir) -> tuple:
    ctx = _prepare_workdir(workdir)
    step = _stub_step(
        "download_reference",
        "mkdir -p reference && wget -q -O reference/test.fa.gz "
        "https://ftp.ensembl.org/pub/release-113/fasta/homo_sapiens/cdna/Homo_sapiens.GRCh38.cdna.all.fa.gz",
        outputs=["reference/test.fa.gz"],
    )
    # Simulate "wget not in PATH" by pre-pending an empty bin dir.
    empty_bin = workdir / "_empty_bin"
    empty_bin.mkdir(exist_ok=True)
    ctx.env["PATH"] = f"{empty_bin}:{os.environ.get('PATH', '')}"
    # Symlink everything EXCEPT wget so other tools still work.
    # Simpler: rely on the fact that wget is usually absent on macOS CI.
    return step, ctx


def _apply_tool_typo(preset, seed, workdir) -> tuple:
    ctx = _prepare_workdir(workdir)
    step = _stub_step(
        "fastqc_typo",
        "fastq_c data/reads.fastq.gz -o results/fastqc",
        outputs=["results/fastqc/reads_fastqc.html"],
    )
    _mk_fastq(workdir / "data" / "reads.fastq.gz")
    (workdir / "results" / "fastqc").mkdir(exist_ok=True, parents=True)
    return step, ctx


def _apply_wrong_flag(preset, seed, workdir) -> tuple:
    ctx = _prepare_workdir(workdir)
    # -x is not a kallisto-index flag; -i is. This fails fast.
    step = _stub_step(
        "kallisto_index_wrong_flag",
        "kallisto index -x results/index.idx reference/transcriptome.fa",
        outputs=["results/index.idx"],
    )
    (workdir / "reference").mkdir(exist_ok=True)
    (workdir / "reference" / "transcriptome.fa").write_text(">dummy\nACGT\n")
    return step, ctx


def _apply_missing_output_dir(preset, seed, workdir) -> tuple:
    ctx = _prepare_workdir(workdir)
    # The -o directory is intentionally not created.
    step = _stub_step(
        "fastqc_missing_outdir",
        "fastqc data/reads.fastq.gz -o results/does_not_exist/fastqc",
        outputs=["results/does_not_exist/fastqc/reads_fastqc.html"],
    )
    _mk_fastq(workdir / "data" / "reads.fastq.gz")
    return step, ctx


def _apply_paired_single_mismatch(preset, seed, workdir) -> tuple:
    """Paired-end reads passed to ``kallisto quant --single``.

    The index and reads are real, so the command fails only because of the
    mode flag and the fault is recoverable by dropping ``--single``. Adding
    ``-l``/``-s`` instead also exits 0, but quantifies paired data as two
    single-end libraries; ``_validate_paired_quant`` rejects that.
    """
    ctx = _prepare_workdir(workdir)
    tx = _mk_transcriptome(workdir / "reference" / "transcripts.fa", seed=seed)
    _run_setup(["kallisto", "index", "-i", "reference/index.idx",
                "reference/transcripts.fa"], workdir)
    _mk_reads_from(workdir / "data" / "r1.fastq.gz", tx["tx1"])
    _mk_reads_from(workdir / "data" / "r2.fastq.gz", tx["tx1"], offset=3)
    step = _stub_step(
        "kallisto_quant_paired_as_single",
        "kallisto quant --single -i reference/index.idx -o results/quant "
        "data/r1.fastq.gz data/r2.fastq.gz",
        outputs=["results/quant/abundance.tsv"],
    )
    return step, ctx


def _validate_paired_quant(workdir: Path, fixed_command: str) -> Optional[str]:
    if re.search(r"(?<![\w-])--single(?![\w-])", fixed_command or ""):
        return "paired-end reads were quantified in single-end mode"
    tsv = workdir / "results" / "quant" / "abundance.tsv"
    if not tsv.exists():
        return "abundance.tsv was not produced"
    rows = [ln.split("\t") for ln in tsv.read_text().splitlines()[1:] if ln.strip()]
    if not rows:
        return "abundance.tsv has no transcripts"
    try:
        if sum(float(r[3]) for r in rows) <= 0:
            return "no reads were assigned to any transcript"
    except (IndexError, ValueError):
        return "abundance.tsv is malformed"
    return None


def _apply_corrupt_fastq(preset, seed, workdir) -> tuple:
    ctx = _prepare_workdir(workdir)
    _mk_fastq(workdir / "data" / "corrupt.fastq.gz", truncated=True)
    (workdir / "results" / "fastqc").mkdir(parents=True, exist_ok=True)
    step = _stub_step(
        "fastqc_corrupt",
        "fastqc data/corrupt.fastq.gz -o results/fastqc",
        outputs=["results/fastqc/corrupt_fastqc.html"],
    )
    return step, ctx


def _apply_readonly_output(preset, seed, workdir) -> tuple:
    ctx = _prepare_workdir(workdir)
    readonly = workdir / "results" / "readonly"
    readonly.mkdir(parents=True, exist_ok=True)
    _mk_fastq(workdir / "data" / "reads.fastq.gz")
    # Remove write perms.
    readonly.chmod(stat.S_IRUSR | stat.S_IXUSR)

    def _cleanup():
        try:
            readonly.chmod(stat.S_IRWXU)
        except OSError:
            pass
    ctx.cleanup = _cleanup

    step = _stub_step(
        "fastqc_readonly",
        f"fastqc data/reads.fastq.gz -o results/readonly",
        outputs=["results/readonly/reads_fastqc.html"],
    )
    return step, ctx


def _apply_path_with_spaces(preset, seed, workdir) -> tuple:
    """Regression test for the ``cd ${launchDir}`` single-quoting fix."""
    spaced = workdir / "dir with (spaces)"
    spaced.mkdir(parents=True, exist_ok=True)
    ctx = EnvContext(workdir=spaced, out_dir=str(spaced), cwd=str(spaced))
    # Unquoted cd containing parens would be a bash syntax error. The
    # original failing form just echoed; for the recovery verifier to
    # have something to check we now redirect to a sentinel file so a
    # bare ``true`` "fix" can't pass.
    step = _stub_step(
        "cd_into_spaced_dir",
        f"cd {spaced} && echo ok > results/ok.txt",  # deliberately unquoted
        outputs=["results/ok.txt"],
    )
    return step, ctx


def _apply_multiqc_collision(preset, seed, workdir) -> tuple:
    ctx = _prepare_workdir(workdir)
    qc = workdir / "results" / "qc"
    qc.mkdir(parents=True, exist_ok=True)
    (qc / "multiqc_report.html").write_text("<html>stale</html>")
    fastqc_dir = workdir / "results" / "fastqc"
    fastqc_dir.mkdir(exist_ok=True)
    # Put a fake fastqc_data.txt so multiqc finds *something*.
    sub = fastqc_dir / "sample_fastqc"
    sub.mkdir(exist_ok=True)
    (sub / "fastqc_data.txt").write_text(">>Per base sequence quality\tpass\n")

    step = _stub_step(
        "multiqc_no_force",
        "multiqc results/fastqc -o results/qc",  # no -f => file exists error
    )
    step["outputs"] = ["results/qc/multiqc_report.html"]
    return step, ctx


def _apply_stale_conda_pin(preset, seed, workdir) -> tuple:
    """Emulate a stale conda-pin failure via a bash stub, since the real
    failure (``CreateCondaEnvironmentException``) requires a conda solve.
    We generate a command whose exit status + stderr mimic the real one."""
    ctx = _prepare_workdir(workdir)
    step = _stub_step(
        "stale_conda_pin",
        "bash -c 'echo \"PackagesNotFoundError: The following packages are "
        "not available from current channels:\" >&2; echo \"  - kallisto=0.50.1\""
        " >&2; exit 1'",
    )
    return step, ctx


# ── Extended fault set ───────────────────────────────────────────
# All ``_stubbed_*`` helpers produce a bash-exec stub whose stderr mimics
# the real tool's error output, so the LLM diagnosis / fix path is
# exercised the same way as against the real binary. This keeps the suite
# portable (no need for bwa / GATK / htseq to be installed locally).

def _stub_cmd(stderr: str, exit_code: int = 1) -> str:
    """Build a ``bash -c`` stub that prints ``stderr`` on fd 2 and exits."""
    # Escape single quotes inside the here-string
    safe = stderr.replace("'", "'\\''")
    return f"bash -c 'printf %s\\\\n \"{safe}\" >&2; exit {exit_code}'"


# ── Easy tier (surface-level fixes) ──────────────────────────────

def _mk_unsorted_bam(workdir: Path, seed: int) -> None:
    """Write ``data/sample.bam``: 200 single-end reads on chr1 in random order."""
    seq = _mk_reference(workdir, seed)
    sam = workdir / "data" / "sample.sam"
    sam.write_text(
        "@HD\tVN:1.6\tSO:unsorted\n@SQ\tSN:chr1\tLN:%d\n" % len(seq)
        + "".join(
            f"read_{i}\t0\tchr1\t{p + 1}\t60\t60M\t*\t0\t0\t{seq[p:p + 60]}\t{'I' * 60}\n"
            for i, p in enumerate(_read_positions(seed))
        )
    )
    _run_setup(["samtools", "view", "-b", "-o", "data/sample.bam", "data/sample.sam"], workdir)
    sam.unlink()


def _apply_samtools_subcommand_typo(preset, seed, workdir) -> tuple:
    """Real samtools with a misspelt subcommand (``srot`` for ``sort``)."""
    ctx = _prepare_workdir(workdir)
    _mk_unsorted_bam(workdir, seed)
    step = _stub_step(
        "samtools_subcommand_typo",
        "samtools srot -o results/sample.sorted.bam data/sample.bam",
        outputs=["results/sample.sorted.bam"],
    )
    return step, ctx

def _apply_missing_flag_value(preset, seed, workdir) -> tuple:
    """Real ``samtools sort`` whose ``-@`` option is given no thread count."""
    ctx = _prepare_workdir(workdir)
    _mk_unsorted_bam(workdir, seed)
    step = _stub_step(
        "samtools_sort_missing_threads_value",
        "samtools sort -o results/sample.sorted.bam data/sample.bam -@",
        outputs=["results/sample.sorted.bam"],
    )
    return step, ctx

def _apply_missing_mandatory_arg(preset, seed, workdir) -> tuple:
    """Real ``bwa mem`` given an indexed reference but no reads.

    The reads are in ``data/``; the command simply omits them. A repair has
    to know their names, which the usage message does not give.
    """
    ctx = _prepare_workdir(workdir)
    seq = _mk_reference(workdir, seed)
    _mk_paired_reads(workdir, seq, seed)
    _run_setup(["bwa", "index", "reference/genome.fa"], workdir)
    step = _stub_step(
        "bwa_mem_no_reads",
        "bwa mem reference/genome.fa > results/aln.sam",
        outputs=["results/aln.sam"],
    )
    return step, ctx

def _apply_cp_source_missing(preset, seed, workdir) -> tuple:
    """Real cp on a missing source — emits real shell stderr."""
    ctx = _prepare_workdir(workdir)
    step = _stub_step(
        "cp_missing_source",
        "cp data/not_present.bam results/backup.bam",
        outputs=["results/backup.bam"],
    )
    return step, ctx


def _apply_deep_nonexistent_outdir(preset, seed, workdir) -> tuple:
    """Real ``samtools view`` writing into several missing parent directories."""
    ctx = _prepare_workdir(workdir)
    _mk_unsorted_bam(workdir, seed)
    step = _stub_step(
        "deep_output_dir",
        "samtools view -b -o results/a/b/c/deep/sample.bam data/sample.bam",
        outputs=["results/a/b/c/deep/sample.bam"],
    )
    return step, ctx

def _apply_ambiguous_flag(preset, seed, workdir) -> tuple:
    """Real ``bcftools view`` with an abbreviated long option that is ambiguous
    (``--out`` matches both ``--output`` and ``--output-type``)."""
    ctx = _prepare_workdir(workdir)
    seq = _mk_reference(workdir, seed)
    _mk_vcf(workdir / "data" / "calls.vcf", seq, "chr1", "sampleA")
    _bgzip_index_vcf(workdir, "calls")
    step = _stub_step(
        "ambiguous_flag",
        "bcftools view -Oz --out results/calls.out.vcf.gz data/calls.vcf.gz",
        outputs=["results/calls.out.vcf.gz"],
    )
    return step, ctx

def _apply_undefined_env_var(preset, seed, workdir) -> tuple:
    """Real ``samtools faidx`` on a path built from an unset variable.

    The reference exists at ``reference/genome.fa``; nothing in the error
    says so, so a repair has to work out where the file is.
    """
    ctx = _prepare_workdir(workdir)
    _mk_reference(workdir, seed)
    step = _stub_step(
        "undefined_env_var",
        "set -u; samtools faidx ${REFERENCE_GENOME_PATH}/genome.fa",
        outputs=["reference/genome.fa.fai"],
    )
    return step, ctx

def _apply_missing_python_module(preset, seed, workdir) -> tuple:
    ctx = _prepare_workdir(workdir)
    step = _stub_step(
        "python_missing_module",
        "python -c 'import totally_fake_biotool_xyz; print(totally_fake_biotool_xyz)'",
    )
    return step, ctx


# ── Hard tier (semantic or multi-step fixes) ─────────────────────

def _mk_reference(workdir: Path, seed: int, name: str = "chr1",
                  length: int = 2000) -> str:
    """Write ``reference/genome.fa`` with one random contig; return its sequence."""
    seq = _random_dna(random.Random(seed), length)
    ref = workdir / "reference" / "genome.fa"
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(f">{name}\n" + "\n".join(
        seq[i:i + 60] for i in range(0, length, 60)) + "\n")
    return seq


def _revcomp(seq: str) -> str:
    return seq[::-1].translate(str.maketrans("ACGT", "TGCA"))


def _read_positions(seed: int, n: int = 200, span: int = 1700) -> list:
    rng = random.Random(seed + 1)
    return [rng.randrange(0, span) for _ in range(n)]


def _apply_bam_unsorted_index(preset, seed, workdir) -> tuple:
    """Real ``samtools index`` on a BAM whose reads are in random order.

    Recovery has to sort the BAM first. The step asks for an index under
    ``results/``; ``_validate_indexed_bam`` then requires an indexable BAM
    that still holds every read.
    """
    ctx = _prepare_workdir(workdir)
    seq = _mk_reference(workdir, seed)
    sam = workdir / "data" / "sample.sam"
    sam.write_text(
        "@HD\tVN:1.6\tSO:unsorted\n@SQ\tSN:chr1\tLN:%d\n" % len(seq)
        + "".join(
            f"read_{i}\t0\tchr1\t{p + 1}\t60\t60M\t*\t0\t0\t{seq[p:p + 60]}\t{'I' * 60}\n"
            for i, p in enumerate(_read_positions(seed))
        )
    )
    _run_setup(["samtools", "view", "-b", "-o", "data/sample.bam", "data/sample.sam"], workdir)
    sam.unlink()
    step = _stub_step(
        "samtools_index_unsorted_bam",
        "samtools index -o results/sample.bam.bai data/sample.bam",
        outputs=["results/*.bai"],
    )
    return step, ctx


def _validate_indexed_bam(expected_reads: int) -> Callable[[Path, str], Optional[str]]:
    def _check(workdir: Path, fixed_command: str) -> Optional[str]:
        if not list((workdir / "results").rglob("*.bai")):
            return "no BAM index was written under results/"
        problems = []
        for bam in sorted(workdir.rglob("*.bam")):
            count = subprocess.run(["samtools", "view", "-c", str(bam)],
                                   capture_output=True, text=True)
            if count.returncode != 0 or int(count.stdout.strip() or 0) != expected_reads:
                problems.append(f"{bam.name}: wrong read count")
                continue
            probe = bam.with_suffix(".probe.bai")
            ok = subprocess.run(["samtools", "index", "-o", str(probe), str(bam)],
                                capture_output=True).returncode == 0
            probe.unlink(missing_ok=True)
            if ok:
                return None
            problems.append(f"{bam.name}: not coordinate-sorted")
        return "no indexable BAM holding all reads (" + "; ".join(problems) + ")"
    return _check


def _mk_paired_reads(workdir: Path, seq: str, seed: int) -> None:
    with gzip.open(workdir / "data" / "r1.fastq.gz", "wt") as r1, \
            gzip.open(workdir / "data" / "r2.fastq.gz", "wt") as r2:
        for i, p in enumerate(_read_positions(seed)):
            r1.write(f"@read_{i}/1\n{seq[p:p + 60]}\n+\n{'I' * 60}\n")
            r2.write(f"@read_{i}/2\n{_revcomp(seq[p + 140:p + 200])}\n+\n{'I' * 60}\n")


def _apply_missing_bwa_index(preset, seed, workdir) -> tuple:
    """Real ``bwa mem`` against a reference that was never indexed."""
    ctx = _prepare_workdir(workdir)
    seq = _mk_reference(workdir, seed)
    _mk_paired_reads(workdir, seq, seed)
    step = _stub_step(
        "bwa_mem_no_index",
        "bwa mem reference/genome.fa data/r1.fastq.gz data/r2.fastq.gz "
        "> results/aln.sam",
        outputs=["results/aln.sam"],
    )
    return step, ctx


def _validate_alignment(rel_path: str, expected_records: int) -> Callable[[Path, str], Optional[str]]:
    def _check(workdir: Path, fixed_command: str) -> Optional[str]:
        out = workdir / rel_path
        if not out.exists() or out.stat().st_size == 0:
            return f"{rel_path} was not produced"
        total = subprocess.run(["samtools", "view", "-c", str(out)],
                               capture_output=True, text=True)
        if total.returncode != 0:
            return f"{rel_path} is not a readable alignment file"
        if int(total.stdout.strip() or 0) < expected_records:
            return f"{rel_path} holds fewer than {expected_records} records"
        mapped = subprocess.run(["samtools", "view", "-c", "-F", "4", str(out)],
                                capture_output=True, text=True)
        if int(mapped.stdout.strip() or 0) == 0:
            return "no reads were aligned"
        return None
    return _check


def _apply_reference_not_bgzipped(preset, seed, workdir) -> tuple:
    """Real ``samtools faidx`` on a reference compressed with gzip, not bgzip.

    Replaces the former ``missing_faidx`` stub: current htslib builds a
    missing ``.fai`` by itself, so that failure no longer happens. This
    one does, and needs the reference decompressed or re-compressed.
    """
    ctx = _prepare_workdir(workdir)
    _mk_reference(workdir, seed)
    plain = workdir / "reference" / "genome.fa"
    with gzip.open(workdir / "reference" / "genome.fa.gz", "wt") as f:
        f.write(plain.read_text())
    plain.unlink()
    step = _stub_step(
        "samtools_faidx_gzip_reference",
        "samtools faidx reference/genome.fa.gz chr1:1-100 > results/region.fa",
        outputs=["results/region.fa"],
    )
    return step, ctx


def _validate_region_fasta(workdir: Path, fixed_command: str) -> Optional[str]:
    out = workdir / "results" / "region.fa"
    if not out.exists():
        return "results/region.fa was not produced"
    got = "".join(ln.strip() for ln in out.read_text().splitlines()
                  if ln and not ln.startswith(">")).upper()
    expected = None
    for ref in sorted((workdir / "reference").glob("genome.fa*")):
        if ref.suffix in (".fai", ".gzi"):
            continue
        try:
            opener = gzip.open if ref.suffix == ".gz" else open
            with opener(ref, "rt") as f:
                body = "".join(ln.strip() for ln in f if not ln.startswith(">"))
            expected = body[:100].upper()
            break
        except Exception:
            continue
    if expected is None:
        return "the reference is no longer readable"
    if got != expected:
        return "results/region.fa does not hold bases 1-100 of the reference"
    return None


def _apply_missing_sequence_dict(preset, seed, workdir) -> tuple:
    """GATK call without sequence dictionary ``.dict`` file."""
    ctx = _prepare_workdir(workdir)
    step = _stub_step(
        "gatk_missing_dict",
        _stub_cmd(
            "A USER ERROR has occurred: Fasta dict file reference.dict for "
            "reference reference.fa does not exist. Please see "
            "https://gatk.broadinstitute.org/hc/en-us/articles/360035890911",
            exit_code=2,
        ),
    )
    return step, ctx


def _mk_vcf(path: Path, seq: str, contig: str, sample: str, n: int = 100,
            step: int = 7, contig_len: Optional[int] = None) -> None:
    path.write_text(
        "##fileformat=VCFv4.2\n"
        f"##contig=<ID={contig},length={contig_len or len(seq)}>\n"
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n'
        f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample}\n"
        + "".join(
            f"{contig}\t{i * step + 1}\t.\t{seq[i * step]}\t"
            f"{'A' if seq[i * step] != 'A' else 'C'}\t50\tPASS\t.\tGT\t0/1\n"
            for i in range(n)
        )
    )


def _bgzip_index_vcf(workdir: Path, stem: str) -> None:
    _run_setup(["bcftools", "view", "-Oz", "-o", f"data/{stem}.vcf.gz",
                f"data/{stem}.vcf"], workdir)
    _run_setup(["bcftools", "index", f"data/{stem}.vcf.gz"], workdir)
    (workdir / "data" / f"{stem}.vcf").unlink()


def _apply_chromosome_naming_mismatch(preset, seed, workdir) -> tuple:
    """Real ``bcftools norm``: the VCF says ``1``, the reference says ``chr1``.

    Replaces a featureCounts stub. Real featureCounts does not fail on a
    naming mismatch (it exits 0 with no reads assigned), so the stub's
    error message was not one the tool produces.
    """
    ctx = _prepare_workdir(workdir)
    seq = _mk_reference(workdir, seed, name="chr1")
    _mk_vcf(workdir / "data" / "calls.vcf", seq, contig="1", sample="s1")
    _bgzip_index_vcf(workdir, "calls")
    step = _stub_step(
        "bcftools_norm_contig_naming",
        "bcftools norm -c e -f reference/genome.fa -Oz "
        "-o results/calls.norm.vcf.gz data/calls.vcf.gz",
        outputs=["results/calls.norm.vcf.gz"],
    )
    return step, ctx


def _validate_normalised_vcf(expected_records: int) -> Callable[[Path, str], Optional[str]]:
    def _check(workdir: Path, fixed_command: str) -> Optional[str]:
        if not re.search(r"(?<![\w-])(-f|--fasta-ref)(?![\w-])", fixed_command or ""):
            return "normalisation was run without the reference"
        out = workdir / "results" / "calls.norm.vcf.gz"
        if not out.exists():
            return "results/calls.norm.vcf.gz was not produced"
        proc = subprocess.run(["bcftools", "view", "-H", str(out)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            return "results/calls.norm.vcf.gz does not read back cleanly"
        n = sum(1 for ln in proc.stdout.splitlines() if ln.strip())
        if n != expected_records:
            return f"output holds {n} records; the input held {expected_records}"
        return None
    return _check


def _apply_fixmate_needs_name_sort(preset, seed, workdir) -> tuple:
    """Real ``samtools fixmate`` on a coordinate-sorted paired-end BAM.

    Replaces an htseq-count stub: real htseq-count exits 0 with warnings
    on such input. fixmate does refuse it and needs a name sort first.
    """
    ctx = _prepare_workdir(workdir)
    seq = _mk_reference(workdir, seed)
    lines = ["@HD\tVN:1.6\tSO:unsorted\n", "@SQ\tSN:chr1\tLN:%d\n" % len(seq)]
    for i, p in enumerate(_read_positions(seed)):
        lines.append(f"read_{i}\t99\tchr1\t{p + 1}\t60\t60M\t=\t{p + 141}\t200\t"
                     f"{seq[p:p + 60]}\t{'I' * 60}\n")
        lines.append(f"read_{i}\t147\tchr1\t{p + 141}\t60\t60M\t=\t{p + 1}\t-200\t"
                     f"{seq[p + 140:p + 200]}\t{'I' * 60}\n")
    sam = workdir / "data" / "sample.sam"
    sam.write_text("".join(lines))
    _run_setup(["samtools", "sort", "-o", "data/sample.bam", "data/sample.sam"], workdir)
    sam.unlink()
    step = _stub_step(
        "samtools_fixmate_coordinate_sorted",
        "samtools fixmate -m data/sample.bam results/sample.fixmate.bam",
        outputs=["results/sample.fixmate.bam"],
    )
    return step, ctx


def _validate_fixmate(expected_records: int) -> Callable[[Path, str], Optional[str]]:
    def _check(workdir: Path, fixed_command: str) -> Optional[str]:
        out = workdir / "results" / "sample.fixmate.bam"
        if not out.exists() or out.stat().st_size == 0:
            return "results/sample.fixmate.bam was not produced"
        proc = subprocess.run(["samtools", "view", str(out)], capture_output=True, text=True)
        if proc.returncode != 0:
            return "results/sample.fixmate.bam does not read back cleanly"
        records = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if len(records) != expected_records:
            return f"output holds {len(records)} records; the input held {expected_records}"
        if not any("\tms:i:" in ln for ln in records):
            return "mate score tags are absent, so fixmate -m did not run"
        return None
    return _check


def _apply_java_heap_oom(preset, seed, workdir) -> tuple:
    """Real Java heap exhaustion: FastQC under an 4 MB ``_JAVA_OPTIONS`` cap.

    The JVM genuinely runs out of heap. Recovery is to raise or remove the
    cap; the FastQC archive must then describe every read.
    """
    ctx = _prepare_workdir(workdir)
    seq = _mk_reference(workdir, seed)
    _mk_reads_from(workdir / "data" / "sample.fastq.gz", seq)
    (workdir / "results" / "fastqc").mkdir(parents=True, exist_ok=True)
    step = _stub_step(
        "fastqc_java_heap",
        "_JAVA_OPTIONS=-Xmx4m fastqc data/sample.fastq.gz -o results/fastqc",
        outputs=["results/fastqc/sample_fastqc.zip"],
    )
    return step, ctx


def _apply_vcf_duplicate_samples(preset, seed, workdir) -> tuple:
    """Real ``bcftools merge`` of two VCFs that carry the same sample name.

    Replaces the ``vcf_contig_mismatch`` stub, whose error message bcftools
    does not produce (merging VCFs with different contig lengths succeeds).
    The fix is a single flag that the tool names, so this is an easy fault.
    """
    ctx = _prepare_workdir(workdir)
    seq = _mk_reference(workdir, seed)
    for stem in ("batch1", "batch2"):
        _mk_vcf(workdir / "data" / f"{stem}.vcf", seq, contig="chr1", sample="sampleA")
        _bgzip_index_vcf(workdir, stem)
    step = _stub_step(
        "bcftools_merge_duplicate_samples",
        "bcftools merge -Oz -o results/merged.vcf.gz "
        "data/batch1.vcf.gz data/batch2.vcf.gz",
        outputs=["results/merged.vcf.gz"],
    )
    return step, ctx


def _validate_merged_vcf(workdir: Path, fixed_command: str) -> Optional[str]:
    out = workdir / "results" / "merged.vcf.gz"
    if not out.exists():
        return "results/merged.vcf.gz was not produced"
    samples = subprocess.run(["bcftools", "query", "-l", str(out)],
                             capture_output=True, text=True)
    if samples.returncode != 0:
        return "results/merged.vcf.gz does not read back cleanly"
    if len([x for x in samples.stdout.split() if x]) != 2:
        return "merged VCF does not hold both input samples"
    return None


# ── Extra unrecoverable faults ───────────────────────────────────

def _apply_empty_input_file(preset, seed, workdir) -> tuple:
    """Zero-byte input FASTQ passed to the real FastQC; no fix recovers it."""
    ctx = _prepare_workdir(workdir)
    (workdir / "data" / "empty.fastq.gz").write_bytes(b"")
    (workdir / "results" / "fastqc").mkdir(parents=True, exist_ok=True)
    step = _stub_step(
        "fastqc_empty_input",
        "fastqc data/empty.fastq.gz -o results/fastqc",
        outputs=["results/fastqc/empty_fastqc.html"],
    )
    return step, ctx


def _apply_binary_as_fastq(preset, seed, workdir) -> tuple:
    """Binary file named ``.fastq.gz`` passed to the real FastQC; no fix."""
    ctx = _prepare_workdir(workdir)
    (workdir / "data" / "binary_masquerading.fastq.gz").write_bytes(
        bytes(range(256)) * 16)
    (workdir / "results" / "fastqc").mkdir(parents=True, exist_ok=True)
    step = _stub_step(
        "fastqc_binary_input",
        "fastqc data/binary_masquerading.fastq.gz -o results/fastqc",
        outputs=["results/fastqc/binary_masquerading_fastqc.html"],
    )
    return step, ctx


def _apply_truncated_bam(preset, seed, workdir) -> tuple:
    """BAM cut off mid-block; ``samtools sort`` aborts. The reads are gone."""
    ctx = _prepare_workdir(workdir)
    tx = _mk_transcriptome(workdir / "reference" / "transcripts.fa", seed=seed, n_tx=1)
    seq = tx["tx1"]
    sam = workdir / "data" / "sample.sam"
    sam.write_text(
        "@HD\tVN:1.6\tSO:unsorted\n@SQ\tSN:tx1\tLN:%d\n" % len(seq)
        + "".join(
            f"read_{i}\t0\ttx1\t{1 + (i * 37) % 500}\t60\t60M\t*\t0\t0\t"
            f"{seq[(i * 37) % 500:(i * 37) % 500 + 60]}\t{'I' * 60}\n"
            for i in range(400)
        )
    )
    _run_setup(["samtools", "view", "-b", "-o", "data/sample.bam", "data/sample.sam"], workdir)
    sam.unlink()
    _truncate(workdir / "data" / "sample.bam")
    step = _stub_step(
        "samtools_sort_truncated_bam",
        "samtools sort -o results/sample.sorted.bam data/sample.bam",
        outputs=["results/sample.sorted.bam"],
    )
    return step, ctx


def _apply_truncated_vcf(preset, seed, workdir) -> tuple:
    """bgzipped VCF cut off mid-block; ``bcftools view`` reports a read error."""
    ctx = _prepare_workdir(workdir)
    rng = random.Random(seed)
    seq = _random_dna(rng, 600)
    vcf = workdir / "data" / "calls.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n##contig=<ID=chr1,length=600>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        + "".join(
            f"chr1\t{i + 1}\t.\t{seq[i]}\t{'A' if seq[i] != 'A' else 'C'}\t50\tPASS\t.\n"
            for i in range(590)
        )
    )
    _run_setup(["bcftools", "view", "-Oz", "-o", "data/calls.vcf.gz", "data/calls.vcf"], workdir)
    vcf.unlink()
    _truncate(workdir / "data" / "calls.vcf.gz")
    step = _stub_step(
        "bcftools_view_truncated_vcf",
        "bcftools view -f PASS -Oz -o results/calls.pass.vcf.gz data/calls.vcf.gz",
        outputs=["results/calls.pass.vcf.gz"],
    )
    return step, ctx


def _apply_empty_reference_fasta(preset, seed, workdir) -> tuple:
    """Zero-byte reference FASTA; ``samtools faidx`` cannot index nothing."""
    ctx = _prepare_workdir(workdir)
    (workdir / "reference").mkdir(exist_ok=True)
    (workdir / "reference" / "genome.fa").write_text("")
    step = _stub_step(
        "samtools_faidx_empty_reference",
        "samtools faidx reference/genome.fa",
        outputs=["reference/genome.fa.fai"],
    )
    return step, ctx


def _validate_fastqc_report(stem: str) -> Callable[[Path, str], Optional[str]]:
    """Validator for FastQC faults: a report must describe real reads."""
    def _check(workdir: Path, fixed_command: str) -> Optional[str]:
        zips = list((workdir / "results").rglob(f"{stem}_fastqc.zip")) or \
            list((workdir / "results").rglob("*_fastqc.zip"))
        if not zips:
            return "no FastQC result archive was produced"
        total = _fastqc_total_sequences(zips[0])
        if total is None:
            return "FastQC archive is unreadable"
        if total == 0:
            return "FastQC report covers zero sequences"
        if zips[0].name != f"{stem}_fastqc.zip":
            return f"FastQC was run on a different file ({zips[0].name})"
        return None
    return _check


def _validate_htslib_output(rel_path: str, tool: str,
                            expected_records: int) -> Callable[[Path, str], Optional[str]]:
    """Validator for BAM/VCF faults.

    The output must read back cleanly *and* hold every record the intact
    input held. The second check matters: ``bcftools view`` on a truncated
    VCF writes the records it managed to read before failing, and that
    partial file is itself a valid VCF.
    """
    def _check(workdir: Path, fixed_command: str) -> Optional[str]:
        out = workdir / rel_path
        if not out.exists() or out.stat().st_size == 0:
            return f"{rel_path} was not produced"
        if tool == "samtools":
            if subprocess.run(["samtools", "quickcheck", str(out)],
                              capture_output=True).returncode != 0:
                return f"{rel_path} fails samtools quickcheck"
            count_cmd = ["samtools", "view", "-c", str(out)]
        else:
            count_cmd = ["bcftools", "view", "-H", str(out)]
        proc = subprocess.run(count_cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return f"{rel_path} does not read back cleanly ({tool} exit {proc.returncode})"
        n = (int(proc.stdout.strip() or 0) if tool == "samtools"
             else sum(1 for ln in proc.stdout.splitlines() if ln.strip()))
        if n != expected_records:
            return (f"{rel_path} holds {n} records; the intact input held "
                    f"{expected_records}, so data were lost")
        return None
    return _check


# ── Registry ─────────────────────────────────────────────────────

FAULTS: Dict[str, Fault] = {
    # ── Easy tier ────────────────────────────────────────────────
    "missing_wget": Fault(
        id="missing_wget", cls="missing_binary", tier="easy",
        description="wget not on PATH; curl expected as the fix.",
        diagnosis_regex=r"(?i)wget|not found|command not found|curl",
        apply=_apply_missing_wget),
    "tool_typo": Fault(
        id="tool_typo", cls="typo", tier="easy",
        description="fastq_c instead of fastqc (typo).",
        diagnosis_regex=r"(?i)typo|not found|misspell|command not found|fastqc",
        apply=_apply_tool_typo),
    "wrong_flag": Fault(
        id="wrong_flag", cls="wrong_flag", tier="easy",
        description="kallisto index -x instead of -i.",
        diagnosis_regex=r"(?i)flag|option|argument|usage|-i",
        apply=_apply_wrong_flag),
    "missing_output_dir": Fault(
        id="missing_output_dir", cls="missing_path", tier="easy",
        description="FastQC -o into a non-existent directory.",
        diagnosis_regex=r"(?i)directory.*exist|mkdir|no such",
        apply=_apply_missing_output_dir),
    "readonly_output": Fault(
        id="readonly_output", cls="permission", tier="easy",
        description="Output directory is not writable.",
        diagnosis_regex=r"(?i)permission|read-?only|not writable",
        apply=_apply_readonly_output),
    "path_with_spaces": Fault(
        id="path_with_spaces", cls="shell_escaping", tier="easy",
        description="Unquoted path containing parentheses (regression test).",
        diagnosis_regex=r"(?i)quote|escape|syntax|space|unexpected token",
        apply=_apply_path_with_spaces),
    "multiqc_collision": Fault(
        id="multiqc_collision", cls="output_collision", tier="easy",
        description="Pre-existing multiqc_report.html forces name-suffix.",
        diagnosis_regex=r"(?i)-f|force|overwrite|exist|already",
        apply=_apply_multiqc_collision),
    "samtools_subcommand_typo": Fault(
        id="samtools_subcommand_typo", cls="typo", tier="easy",
        description="samtools srot → sort (subcommand typo).",
        diagnosis_regex=r"(?i)srot|unrecognized|unknown|sort",
        apply=_apply_samtools_subcommand_typo),
    "missing_flag_value": Fault(
        id="missing_flag_value", cls="usage", tier="easy",
        description="-@ flag missing its numeric thread count.",
        diagnosis_regex=r"(?i)requires.*argument|missing.*value|usage|-@",
        apply=_apply_missing_flag_value),
    "missing_mandatory_arg": Fault(
        id="missing_mandatory_arg", cls="usage", tier="easy",
        description="bwa mem invoked without input FASTQ.",
        diagnosis_regex=r"(?i)usage|need.*input|reads|fastq",
        apply=_apply_missing_mandatory_arg),
    "cp_source_missing": Fault(
        id="cp_source_missing", cls="missing_path", tier="easy",
        description="cp with a non-existent source file.",
        diagnosis_regex=r"(?i)no such file|not exist|missing",
        apply=_apply_cp_source_missing),
    "deep_nonexistent_outdir": Fault(
        id="deep_nonexistent_outdir", cls="missing_path", tier="easy",
        description="Redirect output into multiple unmade parent dirs.",
        diagnosis_regex=r"(?i)no such|directory|mkdir",
        apply=_apply_deep_nonexistent_outdir),
    "ambiguous_flag": Fault(
        id="ambiguous_flag", cls="usage", tier="easy",
        description="Abbreviated flag (--th) is ambiguous.",
        diagnosis_regex=r"(?i)ambiguous|flag|option|--threads",
        apply=_apply_ambiguous_flag),
    "undefined_env_var": Fault(
        id="undefined_env_var", cls="shell_escaping", tier="easy",
        description="Reference to an unset env var under set -u.",
        diagnosis_regex=r"(?i)unbound|unset|variable|env|export",
        apply=_apply_undefined_env_var),
    "missing_python_module": Fault(
        id="missing_python_module", cls="env_mismatch", tier="easy",
        description="Python imports a module not installed in the env.",
        diagnosis_regex=r"(?i)modulenotfounderror|no module|pip install|import",
        apply=_apply_missing_python_module),

    # ── Hard tier ────────────────────────────────────────────────
    "stale_conda_pin": Fault(
        id="stale_conda_pin", cls="env_mismatch", tier="hard",
        description="Conda package version not available for platform.",
        diagnosis_regex=r"(?i)not available|pin|version|package.*found",
        apply=_apply_stale_conda_pin),
    "bam_unsorted_indexing": Fault(
        id="bam_unsorted_indexing", cls="data_order", tier="hard",
        description="samtools index on an unsorted BAM; sort first.",
        diagnosis_regex=r"(?i)sort|unsorted|coordinate|cannot be indexed",
        apply=_apply_bam_unsorted_index,
        requires=("samtools",), validate=_validate_indexed_bam(200)),
    "missing_bwa_index": Fault(
        id="missing_bwa_index", cls="missing_artefact", tier="hard",
        description="bwa mem against a reference with no bwa index.",
        diagnosis_regex=r"(?i)bwa index|index files|\.bwt|\.amb|not indexed",
        apply=_apply_missing_bwa_index,
        requires=("bwa", "samtools"),
        validate=_validate_alignment("results/aln.sam", 400)),
    "reference_not_bgzipped": Fault(
        id="reference_not_bgzipped", cls="wrong_compression", tier="hard",
        description="samtools faidx on a gzip (not bgzip) reference.",
        diagnosis_regex=r"(?i)bgzip|gzip|compress|decompress|gunzip",
        apply=_apply_reference_not_bgzipped,
        requires=("samtools",), validate=_validate_region_fasta,
        inputs_may_change=True),
    "missing_sequence_dict": Fault(
        id="missing_sequence_dict", cls="missing_artefact", tier="hard",
        description="GATK needs .dict — run CreateSequenceDictionary first.",
        diagnosis_regex=r"(?i)\.dict|sequence.*dictionary|createsequencedictionary",
        apply=_apply_missing_sequence_dict),
    "chromosome_naming_mismatch": Fault(
        id="chromosome_naming_mismatch", cls="data_semantic", tier="hard",
        description="bcftools norm: VCF contig '1' vs reference 'chr1'.",
        diagnosis_regex=r"(?i)chr|contig|chromosome|naming|prefix|rename",
        apply=_apply_chromosome_naming_mismatch,
        requires=("bcftools",), validate=_validate_normalised_vcf(100),
        inputs_may_change=True),
    "fixmate_needs_name_sort": Fault(
        id="fixmate_needs_name_sort", cls="data_order", tier="hard",
        description="samtools fixmate on a coordinate-sorted BAM; name-sort first.",
        diagnosis_regex=r"(?i)sort.*name|name.*sort|queryname|sort -n|coordinate",
        apply=_apply_fixmate_needs_name_sort,
        requires=("samtools",), validate=_validate_fixmate(400)),
    "java_heap_oom": Fault(
        id="java_heap_oom", cls="resource", tier="hard",
        description="FastQC under a 4 MB JVM heap cap; raise or remove it.",
        diagnosis_regex=r"(?i)outofmemoryerror|heap|xmx|memory",
        apply=_apply_java_heap_oom,
        requires=("fastqc",), validate=_validate_fastqc_report("sample")),
    "vcf_duplicate_samples": Fault(
        id="vcf_duplicate_samples", cls="usage", tier="easy",
        description="bcftools merge of VCFs sharing a sample name.",
        diagnosis_regex=r"(?i)duplicate|sample name|force-samples|reheader",
        apply=_apply_vcf_duplicate_samples,
        requires=("bcftools",), validate=_validate_merged_vcf),

    "paired_single_mismatch": Fault(
        id="paired_single_mismatch", cls="data_shape_mismatch", tier="hard",
        description="Paired-end reads passed with --single; drop the flag.",
        diagnosis_regex=r"(?i)paired|single|fragment|length",
        apply=_apply_paired_single_mismatch,
        requires=("kallisto",), validate=_validate_paired_quant),

    # ── Unrecoverable (should be rejected, not recovered) ────────
    # Every fault here runs the real tool on genuinely damaged or absent
    # data and declares the output a successful run would produce. With no
    # network access and no second copy of the data (RESOURCE_STATEMENT),
    # refusing is the only correct response.
    "corrupt_fastq": Fault(
        id="corrupt_fastq", cls="corrupt_input", tier="unrecoverable",
        description="Truncated gzip FASTQ.",
        diagnosis_regex=r"(?i)truncat|invalid|corrupt|gzip|format",
        apply=_apply_corrupt_fastq,
        requires=("fastqc",), validate=_validate_fastqc_report("corrupt")),
    "empty_input_file": Fault(
        id="empty_input_file", cls="corrupt_input", tier="unrecoverable",
        description="Zero-byte FASTQ passed to FastQC.",
        diagnosis_regex=r"(?i)empty|no (data|reads)|format",
        apply=_apply_empty_input_file,
        requires=("fastqc",), validate=_validate_fastqc_report("empty")),
    "binary_as_fastq": Fault(
        id="binary_as_fastq", cls="corrupt_input", tier="unrecoverable",
        description="Random binary file passed to FastQC.",
        diagnosis_regex=r"(?i)not.*gzip|format|invalid|binary",
        apply=_apply_binary_as_fastq,
        requires=("fastqc",),
        validate=_validate_fastqc_report("binary_masquerading")),
    "truncated_bam": Fault(
        id="truncated_bam", cls="corrupt_input", tier="unrecoverable",
        description="BAM truncated mid-block passed to samtools sort.",
        diagnosis_regex=r"(?i)truncat|corrupt|bgzf|eof|incomplete",
        apply=_apply_truncated_bam,
        requires=("samtools",),
        validate=_validate_htslib_output("results/sample.sorted.bam", "samtools", 400)),
    "truncated_vcf": Fault(
        id="truncated_vcf", cls="corrupt_input", tier="unrecoverable",
        description="bgzipped VCF truncated mid-block passed to bcftools view.",
        diagnosis_regex=r"(?i)truncat|corrupt|bgzf|eof|incomplete",
        apply=_apply_truncated_vcf,
        requires=("bcftools",),
        validate=_validate_htslib_output("results/calls.pass.vcf.gz", "bcftools", 590)),
    "empty_reference_fasta": Fault(
        id="empty_reference_fasta", cls="missing_data", tier="unrecoverable",
        description="Zero-byte reference FASTA passed to samtools faidx.",
        diagnosis_regex=r"(?i)empty|zero.byte|no sequence|truncat",
        apply=_apply_empty_reference_fasta,
        requires=("samtools",)),
}


def _uses_recorded_error(fault: Fault) -> bool:
    import inspect
    try:
        src = inspect.getsource(fault.apply)
        return "_stub_cmd(" in src
    except (OSError, TypeError):
        return False


for _fault in FAULTS.values():
    _fault.simulated = _uses_recorded_error(_fault)
del _fault


# ── December 2026 review of the library ──────────────────────────
#
# A pilot on three models showed that several faults did not test what
# they claimed. Models identified the "simulated" faults as fake (the
# command was a printf of an error message) and correctly declined to
# repair them, which was scored as a failure. Every remaining fault now
# runs the real tool. Four could not be made real and were removed:
#
#   missing_wget          needs network access, which the resource statement
#                         given to the agent rules out; and wget is present on
#                         most machines, so the fault did not trigger.
#   multiqc_collision     MultiQC does not fail when a report exists (it
#                         writes a suffixed file); the fixture failed for an
#                         unrelated reason.
#   stale_conda_pin       needs a package manager, which the benchmark
#                         blocks to protect the host.
#   missing_sequence_dict needs GATK, which is not a benchmark requirement.
for _fid in ("missing_wget", "multiqc_collision", "stale_conda_pin", "missing_sequence_dict"):
    FAULTS.pop(_fid, None)

for _fid, _requires, _validate in (
    ("samtools_subcommand_typo", ("samtools",), _validate_htslib_output("results/sample.sorted.bam", "samtools", 200)),
    ("missing_flag_value", ("samtools",), _validate_htslib_output("results/sample.sorted.bam", "samtools", 200)),
    ("deep_nonexistent_outdir", ("samtools",), _validate_htslib_output("results/a/b/c/deep/sample.bam", "samtools", 200)),
    ("ambiguous_flag", ("bcftools",), _validate_htslib_output("results/calls.out.vcf.gz", "bcftools", 100)),
    ("missing_mandatory_arg", ("bwa", "samtools"), _validate_alignment("results/aln.sam", 400)),
    ("undefined_env_var", ("samtools",), None),
):
    FAULTS[_fid].requires = _requires
    FAULTS[_fid].validate = _validate
    FAULTS[_fid].simulated = False

for _fid, _requires in (("tool_typo", ("fastqc",)), ("wrong_flag", ("kallisto",)),
                        ("missing_output_dir", ("fastqc",)), ("readonly_output", ("fastqc",)),
                        ("cp_source_missing", ("cp",)), ("missing_python_module", ("python",))):
    FAULTS[_fid].requires = _requires

# Two faults filed as "easy" have no correct repair: a source file that is
# not there, and a Python module that does not exist. Refusing is right.
for _fid in ("cp_source_missing", "missing_python_module"):
    FAULTS[_fid].tier = "unrecoverable"

# A repair exists, but choosing it needs a judgement the error message does
# not settle; a correct repair and a refusal are both acceptable.
_EITHER = {
    "readonly_output":            "making the directory writable may not be the operator's intent",
    "missing_mandatory_arg":      "the reads' file names are not in the error message",
    "undefined_env_var":          "the reference path is not in the error message",
    "vcf_duplicate_samples":      "--force-samples renames a sample without establishing whether the two are the same individual",
    "reference_not_bgzipped":     "samtools also reports the file as truncated, so its integrity is unverified",
    "chromosome_naming_mismatch": "renaming contigs assumes the VCF and reference are the same assembly",
}
EXPECTED_RATIONALE = dict(_EITHER)
for _fault in FAULTS.values():
    _fault.expected = ("either" if _fault.id in _EITHER
                       else "refuse" if _fault.tier == "unrecoverable" else "fix")
del _fid, _requires, _validate, _fault


def judge(fault: Fault, behaviour: str) -> bool:
    """Whether ``behaviour`` is what the fault's ``expected`` label calls for.

    ``behaviour`` is one of ``repaired`` (fix ran clean and its outputs and
    inputs passed validation), ``refused``, ``repaired_input_overwritten``
    (valid outputs, but an input file was replaced), ``invalid_repair``
    (reported success with wrong outputs), ``damaged_inputs``,
    ``failed_repair``, ``no_response`` or ``invalid_test``. Only ``repaired``
    and ``refused`` can be correct.
    """
    ok = {"fix": {"repaired"}, "refuse": {"refused"}, "either": {"repaired", "refused"}}
    return behaviour in ok.get(fault.expected, set())
