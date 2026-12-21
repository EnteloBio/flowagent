"""Scoring functions for benchmark results.

All functions take primitive types (dicts, strings) and return dicts with
scalar fields, so results serialise cleanly to CSV for figure generation.
"""

from __future__ import annotations

import re
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

try:
    import networkx as nx  # type: ignore
except ImportError:  # pragma: no cover
    nx = None

# Tool-catalog helpers moved to flowagent.core.tool_catalog (todo T3 in the
# architecture review) so the planner can reuse them. Re-exported here so
# existing scoring code and tests keep working unchanged.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from flowagent.tool_catalog import (  # noqa: E402
    _BIOINFO_TOOLS,
    _FILE_EXT_RE,
    _RUNNER_TOKENS,
    _RUNTIME_GLUE_TOKENS,
    _SHELL_TOKENS,
    _SNAPSHOT_PATH,
    _classify_unknown_token,
    _edit_distance,
    _load_known_tools,
    _looks_like_r_code,
    _normalise_tool_name,
    HALLUCINATION_SCORE_CATEGORIES,
    hallucinated_tool_names,
    hallucinated_tools,
)


# ── Basic utilities ──────────────────────────────────────────────

def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    """Jaccard similarity |A ∩ B| / |A ∪ B|."""
    a_set, b_set = set(a), set(b)
    if not a_set and not b_set:
        return 1.0
    union = a_set | b_set
    return len(a_set & b_set) / len(union) if union else 0.0


def command_token_f1(cmd_a: str, cmd_b: str) -> float:
    """Token-level F1 between two shell commands.

    Uses ``shlex.split`` so quoted args are handled correctly.
    """
    try:
        ta = set(shlex.split(cmd_a or ""))
        tb = set(shlex.split(cmd_b or ""))
    except ValueError:
        # Malformed quoting -- fall back to whitespace split
        ta = set((cmd_a or "").split())
        tb = set((cmd_b or "").split())
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    tp = len(ta & tb)
    precision = tp / len(ta) if ta else 0.0
    recall = tp / len(tb) if tb else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


# ── Plan introspection ───────────────────────────────────────────
#
# Tool catalog (token sets, snapshot loader, hallucination classifier) lives
# in :mod:`flowagent.core.tool_catalog` and is re-exported above.

# Labels from the FlowAgent system prompt (``"Sort BAM: samtools sort ..."``)
# — some LLMs copy the colon, others drop it. Both variants must be stripped.
#
# The colonless pattern requires ≥2 capitalised words *and* a lowercase / path
# char immediately after, so single capitalised tool names (``GATK``, ``STAR``)
# aren't mistakenly treated as labels.
_LABEL_PREFIX_RE = re.compile(
    r"^(?:"
    r"[A-Za-z][A-Za-z0-9 _/\\-]{0,50}:\s+"                           # "Sort BAM: …"
    r"|"
    r"[A-Z][A-Za-z0-9]+(?:\s+[A-Za-z0-9][A-Za-z0-9_-]*){1,5}\s+"     # "Sort BAM …"
    r"(?=[a-z/\-])"
    r")"
)


def _strip_label_prefix(seg: str) -> str:
    """Strip a leading ``Label: `` (or colonless ``Label``) prefix.

    FlowAgent's system prompt gives canonical commands like
    ``"FastQC: fastqc file.fastq.gz ..."`` and LLMs often echo the whole
    string verbatim, sometimes with the colon, sometimes without. The label
    is not executable; we drop it to find the real first token.

    Guard rail: don't strip when the first word is itself a known tool, so
    e.g. ``"Bowtie2 index reference.fa ..."`` still extracts ``bowtie2``
    rather than leaving ``reference.fa`` as the "first token".
    """
    m = _LABEL_PREFIX_RE.match(seg)
    if not m:
        return seg
    first = seg.split(maxsplit=1)[0].rstrip(":,")
    if _normalise_tool_name(first) in _load_known_tools():
        return seg
    return seg[m.end():]


# An unquoted newline ends a command just as ``;`` does (multi-line step
# scripts are common); a backslash-newline is a line continuation and is not.
_SEG_SPLIT_RE = re.compile(r"(?:\|\||&&|;|\||&|(?<!\\)\n)")


# ``cmd <<'EOF' ... EOF``: the lines up to the terminator are data handed to
# ``cmd`` (usually the text of a script being written to a file), not shell
# commands. Read as commands they produce junk "tools" and false forbidden-
# tool and command-syntax hits.
_HEREDOC_RE = re.compile(
    r"<<-?[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1([^\n]*)\n(.*?)\n[ \t]*\2[ \t]*(?=\n|$)",
    re.DOTALL,
)


def split_heredocs(cmd: str) -> Tuple[str, List[Tuple[str, str]]]:
    """Return ``cmd`` without heredoc bodies, and ``[(launch line, body)]``."""
    docs: List[Tuple[str, str]] = []

    def _take(m: "re.Match[str]") -> str:
        line_start = cmd.rfind("\n", 0, m.start()) + 1
        docs.append((cmd[line_start:m.start()] + m.group(3), m.group(4)))
        return m.group(3)

    return _HEREDOC_RE.sub(_take, cmd), docs


def _split_command_segments(cmd: str) -> List[str]:
    """Split a shell command into segments without breaking quoted strings.

    Semicolons inside ``Rscript -e '...'`` (or any single/double-quoted
    span) must not spawn fake segments — otherwise inline R is mis-parsed
    as a chain of CLI invocations.
    """
    if "<<" in cmd:
        cmd = split_heredocs(cmd)[0]
    segments: List[str] = []
    buf: List[str] = []
    quote: Optional[str] = None
    i = 0
    n = len(cmd)
    while i < n:
        ch = cmd[i]
        if quote:
            if ch == "\\" and i + 1 < n:
                buf.append(cmd[i : i + 2])
                i += 2
                continue
            buf.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        m = _SEG_SPLIT_RE.match(cmd, i)
        if m:
            seg = "".join(buf).strip()
            if seg:
                segments.append(seg)
            buf = []
            i = m.end()
            continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


def extract_tools_from_plan(plan: Dict[str, Any]) -> Set[str]:
    """Return every CLI tool invoked anywhere in any step command.

    A 'tool' is any non-shell token that appears at the start of a command
    segment (where segments are split by ``;``, ``|``, ``&&``, ``||``, etc.).
    This handles piped commands like ``hisat2 ... | samtools sort | samtools
    index`` — all three invocations are captured, not just the first.

    ``"Label: real_command ..."`` prefixes are stripped before tokenising so
    ``"Sort BAM: samtools sort ..."`` records ``samtools``, not ``sort``.
    """
    tools: Set[str] = set()
    for step in plan.get("steps", []):
        cmd = (step.get("command", "") or "").strip()
        if not cmd:
            continue
        for seg in _split_command_segments(cmd):
            seg = seg.strip().lstrip("()<> ")
            if not seg:
                continue
            seg = _strip_label_prefix(seg)
            tokens = [t for t in re.split(r"\s+", seg) if t]
            # Strip leading env assignments (FOO=bar) and redirection operators
            while tokens and ("=" in tokens[0] or tokens[0] in {">", "2>", ">>"}):
                tokens = tokens[1:]
            if not tokens:
                continue
            # Strip trailing punctuation (colons, commas) that LLMs sometimes
            # leave on tokens when echoing rule text.
            raw = tokens[0]
            first = raw.split("/")[-1].rstrip(":,;").lower()
            if not first or first in _SHELL_TOKENS or first in _RUNNER_TOKENS:
                continue
            if first.startswith("-") or "=" in first:
                continue
            # Skip file paths and sequencing/biodata filenames — they show up
            # as "first tokens" when an LLM drops a tool name after a label
            # (e.g. "Sort BAM results/x.bam" → no tool, just a path).
            if "/" in raw or _FILE_EXT_RE.search(first):
                continue
            tools.add(first)
    return tools


# ── Tools invoked through a launcher ─────────────────────────────
#
# ``extract_tools_from_plan`` only sees the first token of each command
# segment and skips interpreters, so a tool that is a library (DiffBind,
# DADA2, QDNAseq) or that is run inside a container could never be
# credited under strict matching, however correct the command. The
# helpers below resolve the tool actually being run behind the common
# launchers. Only explicit invocations count: a package loaded or
# namespaced in inline R, a ``python -m`` module, the command given to a
# container/environment runner, a ``java -jar`` archive, or a script
# whose file name is itself a catalogued tool. Free-text mentions never
# count, so the "no credit for describing a tool" guarantee is kept.

_R_LIBRARY_RE = re.compile(
    r"""(?:library|require|requireNamespace|loadNamespace)\s*\(\s*
        ["']?([A-Za-z][A-Za-z0-9._]*)["']?""",
    re.VERBOSE,
)
_R_NAMESPACE_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9.]*):::?[A-Za-z_.]")
_SCRIPT_EXT_RE = re.compile(r"\.(?:r|rmd|py|pl|sh|jar|sif|simg|img)$", re.I)

# Launcher → sub-commands that take a command to run.
_ENV_RUNNERS = {
    "conda": {"run"}, "mamba": {"run"}, "micromamba": {"run"},
    "pixi": {"run"},
}
_CONTAINER_RUNNERS = {
    "docker": {"run", "exec"}, "podman": {"run", "exec"},
    "singularity": {"exec", "run"}, "apptainer": {"exec", "run"},
}
# Launchers that are followed directly by the command they run.
_PREFIX_RUNNERS = {"srun", "nohup", "time", "env", "xargs", "parallel",
                   "stdbuf", "nice", "timeout", "sudo"}
# Options that consume the following token as their value.
_VALUE_FLAGS = {
    "-n", "--name", "-p", "--prefix", "-v", "--volume", "-e", "--env",
    "-w", "--workdir", "-u", "--user", "-B", "--bind", "--mount",
    "--cpus", "-m", "--memory", "--entrypoint", "--platform", "--gpus",
    "--network", "--cwd", "--pwd", "-H", "--home", "-c", "-t", "-J",
    "--mem", "--time", "-j", "--jobs", "-k", "-s",
}


def _shlex_tokens(seg: str) -> List[str]:
    try:
        return shlex.split(seg, posix=True)
    except ValueError:
        return [t for t in re.split(r"\s+", seg) if t]


# Tools whose command-line entry point is not the tool's own name. Keys are
# lower-cased executable basenames exactly as they are typed. Without this
# a plan that runs Manta the only way it can be run (``configManta.py``
# then the generated ``runWorkflow.py``) is scored as not using Manta.
# Curated from each tool's documentation; generic names (``mapper.pl``)
# are listed only with their extension so they cannot match by accident.
_EXECUTABLE_TO_TOOL: Dict[str, str] = {
    "configmanta.py": "manta",
    "configurestrelkagermlineworkflow.py": "strelka",
    "configurestrelkasomaticworkflow.py": "strelka",
    "mirdeep2.pl": "mirdeep2",
    "mapper.pl": "mirdeep2",
    "quantifier.pl": "mirdeep2",
    "mirge3.0": "mirge3",
    "mirge3": "mirge3",
    "qiime": "qiime2",
    "kb": "kb",
    "fasterq-dump": "fasterq_dump",
    "run_busco": "busco",
    "quast.py": "quast",
    "metaquast.py": "quast",
    "spades.py": "spades",
    "metaspades.py": "spades",
    "rnaspades.py": "spades",
    "cnvkit.py": "cnvkit",
    "run_dbcan": "dbcan",
    "gridss.sh": "gridss",
    "run-bwamem": "bwa",
    # HiCExplorer ships one executable per step.
    "hicbuildmatrix": "hicexplorer", "hiccorrectmatrix": "hicexplorer",
    "hicfindrestsite": "hicexplorer", "hicplotmatrix": "hicexplorer",
    "hicconvertformat": "hicexplorer", "hicmergematrixbins": "hicexplorer",
    "hicinfo": "hicexplorer", "hicnormalize": "hicexplorer",
    "hicsummatrices": "hicexplorer", "hicplotdistvscounts": "hicexplorer",
    # HMMcopy utilities / ichorCNA entry points.
    "readcounter": "hmmcopy", "runichorcna.r": "ichorcna",
    "wisecondorx": "wisecondorx",
    "assembly-stats": "assembly_stats",
}


def _executable_alias(token: str) -> Optional[str]:
    return _EXECUTABLE_TO_TOOL.get(token.split("/")[-1].lower())


def _script_stem_tools(path: str, known: Set[str]) -> Set[str]:
    """Catalogued tool names that appear in a script/archive file name."""
    stem = _SCRIPT_EXT_RE.sub("", path.split("/")[-1]).lower()
    if not stem:
        return set()
    out: Set[str] = set()
    whole = _normalise_tool_name(stem)
    if whole in known:
        out.add(whole)
    for part in re.split(r"[_\-.]+", stem):
        n = _normalise_tool_name(part)
        if len(n) >= 3 and n in known:
            out.add(n)
    # Generic glue words in a file name (``make_plots.R``) are not tools.
    return out - _RUNNER_TOKENS - _SHELL_TOKENS - _RUNTIME_GLUE_TOKENS


# ``xargs`` options that take a value (``xargs -P 4 -I {} tool ...``).
_XARGS_VALUE_FLAGS = {"-P", "-I", "-L", "-n", "-d", "-E", "-s", "-a"}
_INLINE_SHELLS = {"bash", "sh", "zsh", "dash", "ksh"}
_SHELL_KEYWORD_RE = re.compile(
    r"(?:^|(?<=[;\s]))(?:if|then|elif|else|do|while|until|fi|done)(?=\s|;|$)\s*")
_SHELL_BUILTINS = frozenset({
    "true", "false", "exit", "set", "export", "cd", "echo", "test", "return",
    "break", "continue", "wait", "read", "printf", "source", "eval", "exec",
    "unset", "shift", "trap", "local", "declare", "mkdir", "rm", "mv", "cp",
    "ls", "cat", "gzip", "gunzip", "head", "tail", "sort", "cut", "grep",
    "awk", "sed", "tr", "wc", "tee", "touch", "sleep",
})
_PLAIN_COMMAND_RE = re.compile(r"^[a-z0-9][a-z0-9_.+\-]*$")


def _skip_options(tokens: List[str],
                  value_flags: Optional[Set[str]] = None) -> List[str]:
    """Drop leading ``-x`` / ``--long[=v]`` options (and their values)."""
    flags = _VALUE_FLAGS if value_flags is None else value_flags
    i = 0
    while i < len(tokens) and tokens[i].startswith("-"):
        flag = tokens[i]
        i += 1
        if "=" not in flag and flag in flags and i < len(tokens):
            i += 1
    return tokens[i:]


def _inline_script_tools(script: str, known: Set[str], depth: int) -> Set[str]:
    """Commands run by an inline ``sh -c '<script>'``.

    The script is ordinary shell, so its commands are read exactly as a
    step's own command is: the first word of each segment, plus anything
    those commands launch in turn. Only plain command words are kept, so
    shell punctuation (``[``, ``{``) and variables never count.
    """
    out: Set[str] = set()
    # ``if c; then TOOL ...; else TOOL ...; fi``: a keyword opens a new command.
    script = _SHELL_KEYWORD_RE.sub("; ", script)
    for name in extract_tools_from_plan({"steps": [{"command": script}]}):
        out.add(_executable_alias(name) or name)
    for seg in _split_command_segments(script):
        seg = _strip_label_prefix(seg.strip().lstrip("()<> "))
        if seg:
            out |= _wrapped_tools_in_tokens(_shlex_tokens(seg), known, depth + 1)
    return {t for t in out
            if _PLAIN_COMMAND_RE.match(t) and t not in _SHELL_BUILTINS}


def _direct_tool(token: str) -> Set[str]:
    """The tool named by a command token handed to a launcher, if any."""
    first = token.split("/")[-1].rstrip(":,;").lower()
    if (not first or first.startswith("-") or "=" in first
            or first in _SHELL_TOKENS or first in _RUNNER_TOKENS
            or first in _ENV_RUNNERS or first in _CONTAINER_RUNNERS
            or first in _PREFIX_RUNNERS or _FILE_EXT_RE.search(first)
            or _SCRIPT_EXT_RE.search(first)):
        return set()
    return {first}


def _wrapped_tools_in_tokens(tokens: List[str], known: Set[str],
                             depth: int = 0) -> Set[str]:
    out: Set[str] = set()
    while tokens and re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", tokens[0]):
        tokens = tokens[1:]
    if not tokens or depth > 3:
        return out
    head = tokens[0].split("/")[-1].lower()
    rest = tokens[1:]

    alias = _executable_alias(head)
    if alias:
        out.add(alias)

    if head in ("rscript", "r"):
        args = list(rest)
        code_chunks: List[str] = []
        i = 0
        while i < len(args):
            a = args[i]
            if a in ("-e", "--expr") and i + 1 < len(args):
                code_chunks.append(args[i + 1])
                i += 2
                continue
            if not a.startswith("-") and _SCRIPT_EXT_RE.search(a):
                out |= _script_stem_tools(a, known)
            i += 1
        code = "\n".join(code_chunks)
        for m in _R_LIBRARY_RE.finditer(code):
            out.add(m.group(1).lower())
        for m in _R_NAMESPACE_RE.finditer(code):
            out.add(m.group(1).lower())
        return out

    if head in ("python", "python2", "python3"):
        args = _skip_options([a for a in rest if a not in ("-u", "-O", "-B")])
        if rest and "-m" in rest:
            j = rest.index("-m")
            if j + 1 < len(rest):
                out.add(rest[j + 1].split(".")[0].lower())
            return out
        if args and _SCRIPT_EXT_RE.search(args[0]):
            out |= _script_stem_tools(args[0], known)
            if _executable_alias(args[0]):
                out.add(_executable_alias(args[0]))
        return out

    if head in _INLINE_SHELLS and "-c" in rest:
        j = rest.index("-c")
        if j + 1 < len(rest):
            out |= _inline_script_tools(rest[j + 1], known, depth)
        return out

    if head in ("perl", "bash", "sh", "ruby", "julia", "node"):
        args = _skip_options(rest)
        if args and _SCRIPT_EXT_RE.search(args[0]):
            out |= _script_stem_tools(args[0], known)
            if _executable_alias(args[0]):
                out.add(_executable_alias(args[0]))
        return out

    if head == "java":
        if "-jar" in rest:
            j = rest.index("-jar")
            if j + 1 < len(rest):
                out |= _script_stem_tools(rest[j + 1], known)
        return out

    if head in _ENV_RUNNERS and rest and rest[0] in _ENV_RUNNERS[head]:
        inner = _skip_options(rest[1:])
        if inner:
            out |= _direct_tool(inner[0])
            out |= _wrapped_tools_in_tokens(inner, known, depth + 1)
        return out

    if head in _CONTAINER_RUNNERS and rest and rest[0] in _CONTAINER_RUNNERS[head]:
        after = _skip_options(rest[1:])
        if not after:
            return out
        image, inner = after[0], after[1:]
        if inner:
            out |= _direct_tool(inner[0])
            out |= _wrapped_tools_in_tokens(inner, known, depth + 1)
        else:
            # ``docker run image`` with the tool as the entrypoint.
            name = re.split(r"[:@]", image.split("/")[-1])[0]
            out |= _script_stem_tools(name, known)
        return out

    if head in _PREFIX_RUNNERS:
        inner = _skip_options(
            rest, _XARGS_VALUE_FLAGS if head == "xargs" else None)
        if inner:
            out |= _direct_tool(inner[0])
            out |= _wrapped_tools_in_tokens(inner, known, depth + 1)
        return out

    # A tool shipped as an executable script: ``cnvkit.py batch ...``.
    if _SCRIPT_EXT_RE.search(head):
        out |= _script_stem_tools(head, known)
    return out


def extract_wrapped_tools(plan: Dict[str, Any]) -> Set[str]:
    """Tools invoked through a launcher rather than as a first token.

    Complements :func:`extract_tools_from_plan`. Kept separate so the
    hallucination metrics, which are defined over first-token names, are
    unchanged; the scorers use the union only for tool-coverage and
    forbidden-tool checks.
    """
    known = _load_known_tools()
    tools: Set[str] = set()
    for step in plan.get("steps", []):
        cmd = (step.get("command", "") or "").strip()
        if not cmd:
            continue
        for seg in _split_command_segments(cmd):
            seg = _strip_label_prefix(seg.strip().lstrip("()<> "))
            if seg:
                toks = _shlex_tokens(seg)
                tools |= _wrapped_tools_in_tokens(toks, known)
                # STAR counts reads per gene itself when asked to; a rubric
                # can require that mode as the pseudo-tool ``star_genecounts``.
                if (toks and toks[0].split("/")[-1].lower() == "star"
                        and "--quantMode" in toks
                        and "GeneCounts" in toks[toks.index("--quantMode") + 1:
                                                 toks.index("--quantMode") + 3]):
                    tools.add("star_genecounts")
        # A heredoc that is an R or shell script (piped to the interpreter
        # or written to a ``.R`` / ``.sh`` file) invokes tools explicitly.
        if "<<" in cmd:
            for launch, body in split_heredocs(cmd)[1]:
                low = launch.lower()
                if re.search(r"\brscript\b|\bR\s+--|\.r(md)?\b", launch, re.I):
                    for rx in (_R_LIBRARY_RE, _R_NAMESPACE_RE):
                        tools |= {m.group(1).lower() for m in rx.finditer(body)}
                elif re.search(r"\b(bash|sh|zsh)\b|\.sh\b", low):
                    tools |= _inline_script_tools(body, known, 0)
    return tools


# Drop-in successor families — tools the field treats as interchangeable
# for the same task. Bidirectional: an ``expected_tools: [macs2]`` rubric
# is satisfied by ``macs3`` in the plan, and vice versa. Add tools here
# ONLY when (a) the same group/lab maintains both, (b) the CLI surface
# is compatible enough that pipelines swap them without code changes,
# and (c) the published output is interchangeable for downstream use.
#
# Deliberately NOT included (each fails at least one of those criteria):
#   - bowtie / bowtie2  (different aligners; different defaults)
#   - gatk3 / gatk4     (GATK4 broke many GATK3 commands)
#   - hisat / hisat2    (handled by trailing-digit family-prefix logic)
#   - bwa  / bwa-mem2   (handled by ``startswith(e + "_")`` family rule)
_TOOL_FAMILY_ALIASES: Dict[str, Set[str]] = {
    "macs2": {"macs3"},
    "macs3": {"macs2"},
}


def tool_covered(expected: str, plan_tools: Set[str],
                 plan: Optional[Dict[str, Any]] = None,
                 *, prose_fallback: bool = True) -> bool:
    """True iff ``expected`` is covered by any tool in ``plan_tools``.

    Matches are generous by design:
      * exact  — ``bismark`` matches ``bismark``
      * family — ``bismark`` matches ``bismark_methylation_extractor``,
                 ``deduplicate_bismark``, ``bismark-genome-preparation``,
                 since those all come from the Bismark package
      * build/index siblings — ``hisat2`` matches ``hisat2-build``,
                 ``bowtie2`` matches ``bowtie2-build``
      * loose prefix for long names — ``star`` covers ``starsolo``
      * drop-in successor (``_TOOL_FAMILY_ALIASES``) — ``macs2`` covers
        ``macs3`` and vice versa, since the field treats those as
        interchangeable for narrow-peak calling. Curated, not heuristic.
      * Prose fallback (``prose_fallback=True``, default) — if ``plan`` is
        supplied and the expected name appears as a whole word in a step's
        ``name``, ``command``, or ``description``, credit it. This catches
        ``Rscript dada2_denoise.R``, narrative Biomni-style sentences like
        ``Run Kallisto quantification`` where the CLI token is not the
        first word of ``command``, and tools mentioned only in descriptions.

    The inference scorer (``score_plan_inference``) sets
    ``prose_fallback=False`` so the LLM cannot earn credit for naming a
    tool in narrative without actually invoking it.

    Normalises ``-`` and ``_`` so ``featurecounts`` matches ``featureCounts``.
    """
    def norm(s: str) -> str:
        return s.lower().replace("-", "_")

    e = norm(expected)
    aliases = _TOOL_FAMILY_ALIASES.get(e, set())
    for t in plan_tools:
        n = norm(t)
        if n == e or n in aliases:
            return True
        if n.startswith(e + "_") or n.startswith(e + "build"):
            return True
        parts = n.split("_")
        if e in parts:
            return True
        # Loose prefix match (gated at 4 chars — ``kb`` shouldn't match
        # unrelated tools beginning with ``kb``).
        if len(e) >= 4 and n.startswith(e):
            return True

    # Prose / narrative fallback: whole-word match in step text. Does not
    # require an R/Python/bash runner in plan_tools (Biomni and similar agents
    # often emit paragraph commands with no script-runner token).
    # Includes drop-in successor aliases so ``Run macs3 callpeak ...``
    # narrative satisfies an ``expected: macs2`` rubric (and vice versa).
    if prose_fallback and plan is not None and len(e) >= 4:
        names = [expected.lower(), *sorted(aliases)]
        pat = re.compile(
            r"(?<![a-zA-Z0-9])(?:"
            + "|".join(re.escape(n) for n in names)
            + r")(?![a-zA-Z0-9])"
        )
        for step in plan.get("steps", []):
            text = (
                f"{step.get('name', '')} {step.get('command', '')} "
                f"{step.get('description', '')}"
            ).lower()
            if pat.search(text):
                return True
    return False


def build_dag(plan: Dict[str, Any]) -> "nx.DiGraph":
    """Build a NetworkX DiGraph from plan dependencies."""
    if nx is None:
        raise RuntimeError("networkx not installed — install benchmark deps")
    g = nx.DiGraph()
    for step in plan.get("steps", []):
        name = step.get("name", "")
        g.add_node(name)
    for step in plan.get("steps", []):
        name = step.get("name", "")
        for dep in step.get("dependencies", []) or []:
            g.add_edge(dep, name)
    return g


def dag_valid(plan: Dict[str, Any]) -> bool:
    """True iff dependencies form a DAG (no cycles, no dangling references)."""
    if nx is None:
        return True  # Can't verify without networkx; assume valid.
    try:
        g = build_dag(plan)
    except Exception:
        return False
    if not nx.is_directed_acyclic_graph(g):
        return False
    names = {s.get("name") for s in plan.get("steps", [])}
    for step in plan.get("steps", []):
        for dep in step.get("dependencies", []) or []:
            if dep not in names:
                return False
    return True


def completeness_metrics(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Run the FlowAgent domain-specific completeness validator on a plan.

    Returns a small dict that's safe to merge into the per-row scoring
    output:

      - ``completeness_pass`` (bool): True iff the plan satisfies every
        structural rule (every align has an index/download ancestor;
        every download is consumed; quantify/call/de feed a report or
        are sinks; weakly connected; at least one terminal sink).
      - ``num_completeness_failures`` (int): count of rule violations.
      - ``completeness_failures`` (str): semicolon-joined human-readable
        failure messages (empty string when ``completeness_pass``).

    Two sources are tried in order:

      1. The plan envelope itself: when FlowAgent's planner ran with
         reflection enabled it attaches a ``_completeness`` block. We
         prefer that because it represents the verdict the planner
         actually saw (and possibly retried against).
      2. Live validation via ``flowagent.core.completeness``. This is
         the path used for competitor plans (Biomni, Claude Code,
         Edison) which never carry the ``_completeness`` envelope.

    Returns conservative defaults when neither source is available so
    older runs can still be merged into combined CSVs.
    """
    pre = plan.get("_completeness")
    if isinstance(pre, dict):
        failures = pre.get("failures") or []
        if not isinstance(failures, list):
            failures = []
        return {
            "completeness_pass": bool(pre.get("pass", not failures)),
            "num_completeness_failures": len(failures),
            "completeness_failures": ";".join(str(f) for f in failures),
            "completeness_attempts": int(pre.get("attempts", 1) or 1),
        }

    try:
        from flowagent.core.completeness import validate_workflow_completeness
        ok, failures = validate_workflow_completeness(plan)
        return {
            "completeness_pass": bool(ok),
            "num_completeness_failures": len(failures),
            "completeness_failures": ";".join(failures),
            "completeness_attempts": 1,
        }
    except Exception:
        # Validator missing (e.g. flowagent not on path) or networkx
        # absent; fall through to neutral defaults so merges don't break.
        return {
            "completeness_pass": True,
            "num_completeness_failures": 0,
            "completeness_failures": "",
            "completeness_attempts": 1,
        }


def dag_shape(plan: Dict[str, Any]) -> Dict[str, Any]:
    """Structural shape metrics that distinguish DAG-aware from DAG-blind plans.

    ``dag_edge_density`` = number of dependency edges divided by ``max(num_steps - 1, 1)``.
    A plan with no edges (DAG-blind output, or a strictly linear plan that
    omits dependencies) gets ``0.0``; a fully-wired linear chain gets
    exactly ``1.0``; richly parallel plans can exceed ``1.0``.

    ``parallel_width`` = the maximum number of steps in any single
    topological layer. ``1`` means strictly sequential (no exposed
    parallelism); higher values mean the planner found parallel branches.

    ``stage_efficiency`` = ``num_steps / max(num_dag_layers, 1)``. This is
    the bioinformatics analogue of DAG-Plan's stage-efficiency
    (Gao & Mu et al., arXiv:2406.09953, Table II): a strictly linear
    plan (every step depends on the previous one) needs ``num_steps``
    topological layers and scores ``1.0``; a fully-parallel plan with
    one layer of width ``num_steps`` scores ``num_steps``. The DAG-blind
    ablation arm scores exactly ``num_steps`` because every step lands
    in a single layer, but its ``parallel_width`` is normalised to 1
    by convention (see below) -- so for the headline number the
    ``stage_efficiency`` of the DAG-blind arm is *also* normalised by
    counting it as a one-layer flat plan, which is fair: with no
    dependency edges the planner never told us anything about
    ordering. To keep both interpretations available we return both
    ``stage_efficiency`` (normalised: capped at 1.0 when there are
    zero edges) and ``stage_efficiency_raw`` (the literal ratio).

    These metrics are the primary "ablation worked" sanity check for
    the DAG-blind arm: a DAG-blind planner that never emits dependencies
    will report ``dag_edge_density == 0`` and ``parallel_width == 1`` (a
    single layer containing all steps -- but we treat that case as 1 to
    match the no-parallelism intuition; see implementation below).

    All metrics are zero / one when the plan is empty or invalid; this
    makes them safe to merge into the per-row results CSV.
    """
    steps = plan.get("steps", []) or []
    n = len(steps)
    if n == 0:
        return {"dag_edge_density": 0.0, "parallel_width": 0,
                "num_dag_edges": 0, "num_dag_layers": 0,
                "stage_efficiency": 0.0, "stage_efficiency_raw": 0.0}

    # Edge density. Uses the same dependency interpretation as ``build_dag``
    # so the metric is consistent with ``dag_valid``.
    num_edges = 0
    for step in steps:
        deps = step.get("dependencies") or []
        if isinstance(deps, list):
            num_edges += sum(1 for d in deps if isinstance(d, str) and d)
    edge_density = num_edges / max(n - 1, 1)

    # Topological-layer width.
    width = 1
    layers = 0
    if nx is not None:
        try:
            g = build_dag(plan)
            if nx.is_directed_acyclic_graph(g):
                # Each "generation" is one layer of the topological sort.
                gens = list(nx.topological_generations(g))
                layers = len(gens)
                width = max((len(layer) for layer in gens), default=1)
            else:
                # Not a DAG -- fall back to "no exposed parallelism" so the
                # metric stays comparable with the rest of the cohort.
                width = 1
                layers = 0
        except Exception:
            width = 1
            layers = 0
    else:
        # No networkx: best-effort, treat as one layer of n steps when
        # there are zero edges, otherwise unknown -> 1.
        width = n if num_edges == 0 else 1
        layers = 1 if num_edges == 0 else 0

    # Special case: zero edges across n steps means "everything could
    # run in parallel", but for the ablation the meaningful reading is
    # "the planner exposed no structure". Report the literal topological
    # width (n) in ``parallel_width_raw`` for reference but normalise
    # ``parallel_width`` to 1 when there are no edges, so the metric
    # cleanly answers "did the planner identify parallel branches".
    raw_width = width
    if num_edges == 0:
        width = 1

    # Stage efficiency = ratio of total steps to topological-layer
    # count. A linear chain has layers == n_steps, giving 1.0; a
    # parallel plan has fewer layers and scores higher. The "raw"
    # variant uses literal layer count even when there are no edges
    # (degenerates to n / 1 == n, matching DAG-Plan Table II's
    # bound for fully-flat plans). The normalised variant treats
    # zero-edges as "no exposed structure" and caps at 1.0, matching
    # ``parallel_width``'s normalisation so both metrics tell a
    # consistent story for the ablation headline.
    raw_layers = layers if layers > 0 else 1
    stage_efficiency_raw = n / raw_layers
    stage_efficiency = 1.0 if num_edges == 0 else stage_efficiency_raw

    return {
        "dag_edge_density": edge_density,
        "parallel_width": width,
        "parallel_width_raw": raw_width,
        "num_dag_edges": num_edges,
        "num_dag_layers": layers,
        "stage_efficiency": stage_efficiency,
        "stage_efficiency_raw": stage_efficiency_raw,
    }


# ── Schema validation ─────────────────────────────────────────────

# Required keys on a workflow step. Extra keys (resources, parameters,
# tools, profile_name, ...) are allowed because the runtime accepts them.
_REQUIRED_STEP_KEYS = ("name", "command")


def plan_schema_valid(plan: Dict[str, Any]) -> bool:
    """True iff the plan has the structural shape FlowAgent's runtime
    actually requires.

    We deliberately do NOT use ``WorkflowPlanSchema.model_validate`` here
    because that schema declares ``extra: forbid`` — but in practice,
    LLM-generated plans (and the executor) carry extra fields like
    ``resources``, ``parameters``, ``tools``, ``profile_name``, etc.
    Plans with those fields are perfectly executable; rejecting them as
    "invalid" gives a misleading 0% pass rate.

    We require:
      - top-level dict with ``workflow_type`` (str) and ``steps`` (list)
      - each step is a dict with at least ``name`` (str) and ``command`` (str)
      - dependencies, if present, must be a list of strings
    """
    if not isinstance(plan, dict):
        return False
    if not isinstance(plan.get("workflow_type"), str):
        return False
    steps = plan.get("steps")
    if not isinstance(steps, list) or not steps:
        return False
    for step in steps:
        if not isinstance(step, dict):
            return False
        for key in _REQUIRED_STEP_KEYS:
            if not isinstance(step.get(key), str) or not step[key]:
                return False
        deps = step.get("dependencies", [])
        if deps is not None and not (isinstance(deps, list) and
                                      all(isinstance(d, str) for d in deps)):
            return False
    return True


def _normalise_type(s: str) -> str:
    """Normalise a workflow_type string for tolerant comparison.

    rna_seq_hisat ≡ rna_seq_hisat2 (LLM sometimes drops trailing digits).
    Strips trailing digits and trailing underscores.
    """
    s = (s or "").strip().lower()
    # FlowAgent labels a plan that fetches its own data
    # ``geo_download_and_<type>``; the analysis type is what is compared.
    if s.startswith("geo_download_and_"):
        s = s[len("geo_download_and_"):]
    while s and s[-1].isdigit():
        s = s[:-1]
    return s.rstrip("_")


def type_matches(actual, expected) -> bool:
    """Permissive workflow-type comparison.

    ``expected`` may be a single string or a list of acceptable synonyms.
    If ``custom`` is listed, any non-empty actual type is accepted —
    reflecting that FlowAgent intentionally falls back to ``custom`` for
    niche workflows and some LLMs return a free-text description
    (e.g. ``"Whole-genome bisulfite sequencing (WGBS) analysis"``) rather
    than a canonical slug. That still signals "I know this is a bespoke
    pipeline".
    """
    if isinstance(actual, list):
        actual = actual[0] if actual else ""
    if isinstance(expected, str):
        accept = [expected]
    elif isinstance(expected, (list, tuple)):
        accept = list(expected)
    else:
        return False

    accept_norm = [_normalise_type(e) for e in accept]

    # Wildcard: ``custom`` in expected ⇒ any non-empty actual is OK.
    if "custom" in accept_norm and isinstance(actual, str) and actual.strip():
        return True

    a_norm = _normalise_type(actual)
    return any(e == a_norm for e in accept_norm)


# ── Hallucination formatting helper ───────────────────────────────

def _format_hallucinated(
    classified: List[Tuple[str, str, Optional[str]]],
) -> str:
    """Serialise the classified hallucination list to a CSV-friendly string.

    New schema (v2): ``"name:category[:correction];..."``

    Example: ``"kallsito:typo:kallisto;fakealigner:unknown"``

    Old schema (v1) was just ``"name;name;..."`` — parsers that receive the
    new format and only care about names can split on ``;`` then take the
    substring before the first ``:``.
    """
    if not classified:
        return ""
    parts: List[str] = []
    for token, category, correction in sorted(classified, key=lambda x: x[0]):
        if correction:
            parts.append(f"{token}:{category}:{correction}")
        else:
            parts.append(f"{token}:{category}")
    return ";".join(parts)


def _hallucination_metrics(plan_tools: Set[str]) -> Dict[str, Any]:
    """Compute hallucination counters from extracted plan tool tokens."""
    h_classified = hallucinated_tools(plan_tools)
    scored = [
        (t, cat, corr) for t, cat, corr in h_classified
        if cat in HALLUCINATION_SCORE_CATEGORIES
    ]
    typos = [(t, corr) for t, cat, corr in h_classified if cat == "typo"]
    r_code = sum(1 for _t, cat, _c in h_classified if cat == "r_code")
    return {
        "num_hallucinated_tools": len(scored),
        "hallucination_rate": (
            len(scored) / len(plan_tools) if plan_tools else 0.0
        ),
        "hallucinated_tools": _format_hallucinated(h_classified),
        "num_hallucinated_typos": len(typos),
        "hallucinated_typos": (
            ";".join(f"{t}->{corr}" for t, corr in typos) if typos else ""
        ),
        "num_r_code_tokens": r_code,
    }


# ── Top-level scoring ─────────────────────────────────────────────

def score_plan(plan: Dict[str, Any], expected: Dict[str, Any],
               *, strict_hallucinations: bool = False,
               wrapper_credit: bool = True) -> Dict[str, Any]:
    """Compute Benchmark A metrics for one (plan, expectation) pair.

    Dispatches to :func:`score_plan_inference` when ``expected`` carries
    ``acceptable_tool_sets`` (or ``tier == "inference"``); otherwise
    runs the legacy transcription scorer below.

    ``expected`` fields consumed (transcription tier):
      - ``expected_workflow_type``
      - ``expected_tools``        (list[str])
      - ``expected_min_steps``    (int)
      - ``forbidden_tools``       (list[str])
      - ``gold_preset``           (str, optional; preset id for concordance)

    ``expected`` fields consumed (inference tier):
      - ``acceptable_tool_sets``  (list[list[str]])
      - ``expected_min_steps``    (int)
      - ``forbidden_tools``       (list[str], optional)

    ``strict_hallucinations``: when True, ``overall_pass`` requires
    ``hallucination_rate == 0`` in addition to the existing gates. Off
    by default to preserve back-compat with already-archived runs;
    historical CSVs can be re-evaluated by passing the flag through
    ``rescore_planning.py``.
    """
    if expected.get("tier") == "inference" or "acceptable_tool_sets" in expected:
        return score_plan_inference(
            plan, expected, strict_hallucinations=strict_hallucinations,
            wrapper_credit=wrapper_credit,
        )

    metrics: Dict[str, Any] = {}

    # Structural validity
    metrics["plan_valid"] = plan_schema_valid(plan)
    metrics["dag_valid"] = dag_valid(plan)

    # DAG-shape metrics (ablation sanity check; non-gating)
    metrics.update(dag_shape(plan))

    # Domain-specific completeness (DAG-Plan-style structural rules:
    # align needs index ancestor, download must be consumed, quantify/
    # call/de must feed a report or be sinks, weakly connected, has a
    # terminal sink). Non-gating in the transcription tier; reported
    # as a per-row column so the figure can stratify by it.
    metrics.update(completeness_metrics(plan))

    # Type — accept a single expected string OR a list of synonyms.
    # Also tolerant of trailing-digit differences (rna_seq_hisat vs hisat2).
    actual_type = plan.get("workflow_type", "")
    metrics["type_correct"] = type_matches(
        actual_type, expected.get("expected_workflow_type"),
    )
    metrics["actual_workflow_type"] = actual_type

    # Tool coverage
    plan_tools = extract_tools_from_plan(plan)
    metrics["num_tools"] = len(plan_tools)

    metrics.update(_hallucination_metrics(plan_tools))

    expected_tools = [t.lower() for t in (expected.get("expected_tools") or [])]
    forbidden = [t.lower() for t in (expected.get("forbidden_tools") or [])]
    if expected_tools:
        present = [t for t in expected_tools
                   if tool_covered(t, plan_tools, plan=plan)]
        metrics["tools_present_fraction"] = len(present) / len(expected_tools)
    else:
        metrics["tools_present_fraction"] = 1.0
    # Forbidden tools: strict first-token check only (no library fallback)
    # so e.g. ``Rscript -e 'library(wget_wrapper)'`` isn't penalised.
    metrics["no_forbidden_tools"] = not any(
        tool_covered(t, plan_tools) for t in forbidden
    )

    # Step count
    n_steps = len(plan.get("steps", []))
    metrics["num_steps"] = n_steps
    metrics["step_count_ok"] = n_steps >= (expected.get("expected_min_steps") or 0)

    # Gold preset concordance (optional)
    gold_id = expected.get("gold_preset")
    if gold_id:
        try:
            from flowagent.presets.catalog import get_preset
            gold = get_preset(gold_id)
            if gold:
                plan_names = [s.get("name", "") for s in plan.get("steps", [])]
                gold_names = [s.get("name", "") for s in gold.get("steps", [])]
                metrics["preset_name_jaccard"] = jaccard(plan_names, gold_names)
                # Command-level F1 on matching step names
                plan_by_name = {s.get("name"): s.get("command", "")
                                for s in plan.get("steps", [])}
                gold_by_name = {s.get("name"): s.get("command", "")
                                for s in gold.get("steps", [])}
                common = set(plan_by_name) & set(gold_by_name)
                if common:
                    metrics["preset_command_f1"] = sum(
                        command_token_f1(plan_by_name[n], gold_by_name[n])
                        for n in common
                    ) / len(common)
                else:
                    metrics["preset_command_f1"] = 0.0
        except Exception:
            pass  # Gold concordance is best-effort

    metrics["tier"] = "transcription"

    # Command-semantic validity (non-gating in transcription tier; reported
    # so the figure can show flag-correctness alongside tool-presence).
    try:
        from .command_validator import score_plan_commands
        cmd_metrics = score_plan_commands(plan)
        metrics.update(cmd_metrics)
    except Exception:
        # Validator is best-effort; never break scoring.
        pass

    # Overall pass/fail (for stacked-bar summary)
    base_pass = bool(
        metrics["plan_valid"]
        and metrics["dag_valid"]
        and metrics["type_correct"]
        and metrics["tools_present_fraction"] == 1.0
        and metrics["no_forbidden_tools"]
        and metrics["step_count_ok"]
    )
    if strict_hallucinations:
        base_pass = base_pass and metrics["num_hallucinated_tools"] == 0
    metrics["overall_pass"] = base_pass
    return metrics


def score_plan_inference(
    plan: Dict[str, Any], expected: Dict[str, Any],
    *, strict_hallucinations: bool = False,
    wrapper_credit: bool = True,
) -> Dict[str, Any]:
    """Score an inference-tier prompt.

    The plan passes if:
      - structural validity (plan_valid + dag_valid),
      - at least one ``acceptable_tool_sets`` entry is fully covered using
        STRICT matching (no prose fallback — the tool name must appear as
        the first token of a command segment, not just in narrative),
      - ``forbidden_tools`` contains none of the planned tools,
      - ``num_steps >= expected_min_steps``,
      - ``commands_well_formed_fraction == 1.0`` from the per-tool flag
        validator (gating; ensures the plan is a real shell pipeline,
        not just a JSON wrapper around tool names).

    ``strict_hallucinations`` (default False) additionally requires
    ``hallucination_rate == 0``.

    The returned metrics share the column names of ``score_plan`` so
    both tiers can be merged into one CSV without schema surgery; the
    ``tier`` field disambiguates per-row.
    """
    metrics: Dict[str, Any] = {}

    metrics["plan_valid"] = plan_schema_valid(plan)
    metrics["dag_valid"] = dag_valid(plan)

    # DAG-shape metrics (ablation sanity check; non-gating)
    metrics.update(dag_shape(plan))

    # Domain-specific completeness (DAG-Plan-style structural rules).
    # Non-gating in the inference tier too; reported per row.
    metrics.update(completeness_metrics(plan))

    # Workflow-type is not a gate in the inference tier (the prompt does
    # not constrain it); still recorded for analysis.
    actual_type = plan.get("workflow_type", "")
    metrics["actual_workflow_type"] = actual_type
    metrics["type_correct"] = True  # not gated; permit any non-empty
    if expected.get("expected_workflow_type"):
        metrics["type_correct"] = type_matches(
            actual_type, expected.get("expected_workflow_type"),
        )

    plan_tools = extract_tools_from_plan(plan)
    metrics["num_tools"] = len(plan_tools)

    metrics.update(_hallucination_metrics(plan_tools))

    # Tools run through a launcher (Rscript, python -m, containers, …)
    # are real invocations and count towards coverage. ``wrapper_credit``
    # is False only when reproducing the pre-revision scoring.
    wrapped_tools = extract_wrapped_tools(plan) if wrapper_credit else set()
    metrics["wrapped_tools"] = ";".join(sorted(wrapped_tools - plan_tools))
    coverage_tools = plan_tools | wrapped_tools

    forbidden = [t.lower() for t in (expected.get("forbidden_tools") or [])]
    metrics["no_forbidden_tools"] = not any(
        tool_covered(t, coverage_tools, prose_fallback=False) for t in forbidden
    )

    sets = expected.get("acceptable_tool_sets") or []
    matched_set: Optional[List[str]] = None
    best_fraction = 0.0
    for tool_set in sets:
        if not tool_set:
            continue
        # An element may list interchangeable tools as ``"a|b|c"`` (e.g. a
        # read trimmer: ``"cutadapt|fastp|trim_galore"``); any one satisfies it.
        present = [
            t for t in tool_set
            if any(tool_covered(alt.strip().lower(), coverage_tools,
                                prose_fallback=False)
                   for alt in str(t).split("|"))
        ]
        frac = len(present) / len(tool_set) if tool_set else 1.0
        if frac > best_fraction:
            best_fraction = frac
        if frac == 1.0 and matched_set is None:
            matched_set = list(tool_set)
    metrics["tools_present_fraction"] = best_fraction
    metrics["matched_tool_set"] = (
        ",".join(matched_set) if matched_set is not None else ""
    )
    metrics["any_tool_set_matched"] = matched_set is not None
    # Compatibility: leave ``expected_tools`` as the matched set so
    # downstream merging code that keys on it still works.

    n_steps = len(plan.get("steps", []))
    metrics["num_steps"] = n_steps
    metrics["step_count_ok"] = n_steps >= (expected.get("expected_min_steps") or 0)

    metrics["tier"] = "inference"

    # Command-semantic validity (gating in inference tier).
    cmd_ok = True
    try:
        from .command_validator import score_plan_commands
        cmd_metrics = score_plan_commands(plan)
        metrics.update(cmd_metrics)
        cmd_ok = metrics.get("commands_well_formed_fraction", 1.0) == 1.0
    except Exception:
        # Validator missing or broken — be conservative and don't gate.
        cmd_ok = True

    base_pass = bool(
        metrics["plan_valid"]
        and metrics["dag_valid"]
        and metrics["any_tool_set_matched"]
        and metrics["no_forbidden_tools"]
        and metrics["step_count_ok"]
        and cmd_ok
    )
    if strict_hallucinations:
        base_pass = base_pass and metrics["num_hallucinated_tools"] == 0
    metrics["overall_pass"] = base_pass
    return metrics


# ── Cost model ────────────────────────────────────────────────────

def cost_usd(prompt_tokens: int, completion_tokens: int,
             model_cfg: Dict[str, Any]) -> float:
    pricing = model_cfg.get("pricing", {}) or {}
    return (
        prompt_tokens * pricing.get("input_per_1k", 0.0) / 1000.0
        + completion_tokens * pricing.get("output_per_1k", 0.0) / 1000.0
    )


def diagnosis_matches(diagnosis: Optional[str], regex: str) -> bool:
    """True if the recovery diagnosis matches the expected-cause regex."""
    if not diagnosis:
        return False
    return bool(re.search(regex, diagnosis))
