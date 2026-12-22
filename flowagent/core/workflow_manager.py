"""Workflow manager for coordinating LLM-based workflow execution."""

from pathlib import Path
from typing import Dict, Any, Optional, List, Union
import logging
import asyncio
import hashlib
import networkx as nx
import json
import os
import re
import shutil
import sys
import time
from datetime import datetime, timezone
from flowagent.config.settings import Settings

from ..utils.logging import get_logger
from ..utils import file_utils
from ..utils.dependency_manager import DependencyManager
from .llm import LLMInterface
from .executor import Executor
from .executor_factory import ExecutorFactory
from .agent_types import WorkflowStep, Workflow
from .workflow_dag import WorkflowDAG
from .executors import normalize_step_status, step_status_failed, step_status_succeeded
from .smart_resume import detect_completed_steps, filter_workflow_steps
from ..agents.agentic.analysis_system import AgenticAnalysisSystem

logger = get_logger(__name__)

class WorkflowManager:
    """Manages workflow execution and coordination."""
    
    def __init__(self, executor_type: str = "local"):
        """Initialize the workflow manager.
        
        Args:
            executor_type: Type of executor to use (local, slurm, etc.)
        """
        self.logger = get_logger(__name__)
        self.llm = LLMInterface()
        self.dependency_manager = DependencyManager()
        self.executor_type = executor_type

        # Get settings
        self.settings = Settings()

        # Special handling for Kubernetes executor
        if self.executor_type == "kubernetes" and not self.settings.KUBERNETES_ENABLED:
            self.logger.warning("Kubernetes executor requested but not enabled in settings. Defaulting to 'local'")
            self.executor_type = "local"

        # Factory executor for advanced backends (CGAT, HPC, Kubernetes, Nextflow, Snakemake)
        self.executor = ExecutorFactory.create(self.executor_type)
        # Legacy Executor wraps subprocess-based step execution for local/slurm
        self._legacy_executor = Executor(executor_type if executor_type in ("local", "slurm") else "local")
        # Prefer factory executor when it supports execute_step
        self._step_executor = (
            self.executor if hasattr(self.executor, "execute_step") else self._legacy_executor
        )

        # Get initial working directory
        self.initial_cwd = os.getcwd()
        self.logger.info(f"Initial working directory: {self.initial_cwd}")
        self.logger.info(f"Using {self.executor_type} executor (via ExecutorFactory)")
            
        self.analysis_system = AgenticAnalysisSystem()

    @staticmethod
    def _file_checksum(filepath: str) -> str:
        """Compute SHA-256 checksum for a file (first 10 MB)."""
        h = hashlib.sha256()
        try:
            with open(filepath, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
                    if f.tell() > 10 * (1 << 20):
                        break
            return h.hexdigest()
        except Exception:
            return "unavailable"

    def _write_manifest(self, output_dir: str, prompt: Optional[str],
                        workflow_plan: Dict[str, Any],
                        results: List[Dict[str, Any]]):
        """Emit workflow_manifest.json for reproducibility."""
        settings = self.settings

        # Collect input file checksums from the plan
        input_checksums = {}
        for step in workflow_plan.get("steps", []):
            for output_pattern in step.get("outputs", []):
                import glob as _glob
                for f in _glob.glob(os.path.join(output_dir, output_pattern)):
                    if os.path.isfile(f):
                        input_checksums[os.path.relpath(f, output_dir)] = self._file_checksum(f)

        # Who wrote each step, and which steps were rewritten after failing.
        provenance = None
        try:
            import copy as _copy
            provenance = _copy.deepcopy(workflow_plan.get("_provenance"))
            if provenance is None:      # plan not made in this process (resumed or supplied)
                raise LookupError("plan carries no provenance record")
            revised = getattr(self.llm, "_model_revised", set())
            for row in provenance["steps"]:
                row["revised_by_model"] = bool(row.get("revised_by_model")) or row["name"] in revised
            provenance["n_revised_by_model"] = sum(r["revised_by_model"] for r in provenance["steps"])
            recovered = {r.get("step_name") for r in results if r.get("fixed_command") or r.get("recovery_diagnosis")}
            for row in provenance["steps"]:
                row["recovered_by_model"] = row["name"] in recovered
            provenance["n_recovered_by_model"] = sum(r["recovered_by_model"] for r in provenance["steps"])
        except Exception as prov_err:
            self.logger.debug("Step provenance not recorded: %s", prov_err)

        manifest = {
            "flowagent_version": "0.2.0",
            "step_provenance": provenance,
            "prompt": prompt,
            "llm_provider": settings.LLM_PROVIDER,
            "llm_model": settings.LLM_MODEL,
            "executor_type": self.executor_type,
            "workflow_plan": workflow_plan,
            "step_results": [
                {"name": r.get("step_name", "?"), "status": r.get("status", "?")}
                for r in results
            ],
            "output_checksums": input_checksums,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        manifest_path = os.path.join(output_dir, "workflow_manifest.json")
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        self.logger.info("Manifest written to %s", manifest_path)

    def _write_checkpoint(self, checkpoint_dir: str, workflow_plan: Dict[str, Any],
                          output_dir: str, completed_steps: List[str],
                          prompt: Optional[str] = None):
        """Persist checkpoint.json so that resume_workflow can reload state."""
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint = {
            "workflow_plan": workflow_plan,
            "output_dir": output_dir,
            "completed_steps": completed_steps,
            "prompt": prompt,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        path = os.path.join(checkpoint_dir, "checkpoint.json")
        with open(path, "w") as f:
            json.dump(checkpoint, f, indent=2)
        self.logger.debug("Checkpoint written: %s (%d steps done)", path, len(completed_steps))

    # ── LLM error recovery ────────────────────────────────────

    @staticmethod
    def _extract_executables(command: str) -> List[str]:
        """Extract executable names from a shell command string."""
        SHELL_BUILTINS = frozenset({
            "for", "do", "done", "if", "then", "else", "fi", "while",
            "until", "case", "esac", "in", "export", "cd", "echo",
            "true", "false", "test", "[", "[[", "set", "unset",
            "local", "return", "break", "continue", "shift",
        })
        segments = re.split(r'\s*[|;&]+\s*', command)
        executables = []
        for seg in segments:
            tokens = seg.strip().split()
            if not tokens:
                continue
            first = tokens[0]
            # Skip builtins, variable assignments, sub-shell parens
            if first in SHELL_BUILTINS or "=" in first or first.startswith("("):
                continue
            # Strip leading path (e.g. /usr/bin/env)
            executables.append(os.path.basename(first))
        return list(dict.fromkeys(executables))  # dedupe, preserve order

    # ── Integrity of the files a step writes ─────────────────────
    async def _damaged_outputs(self, step: Dict[str, Any], started: float,
                               other_commands: Optional[List[str]] = None):
        """Damaged files among those written since *started*.

        Returns ``(own, foreign)``, each mapping a path to the reason.
        ``own`` are files this step wrote. ``foreign`` are files that were
        left unexamined earlier, because other steps were running, and
        that this step does not name.

        Steps of one batch run at the same time, so a file that is new and
        incomplete may simply still be being written by another step. While
        other steps are running, a file is examined only if this step's
        command or declared outputs name it, no running step names it, and
        it is not changing. Every other new file is set aside and examined
        the next time a check runs with nothing else running.
        """
        import asyncio as _asyncio
        from . import integrity
        from .live_catalog import url_content_length
        root = Path(os.getcwd())
        others = [c for c in (other_commands or []) if c]
        seen = self.__dict__.setdefault("_integrity_seen", {})
        pending = self.__dict__.setdefault("_integrity_pending", set())
        known = self.__dict__.get("_damaged_files", {})
        mine_text = " ".join([str(step.get("command", ""))] + [str(o) for o in (step.get("outputs") or [])])

        def _stamp(p):
            try:
                st = os.stat(p)
                return (st.st_mtime, st.st_size)
            except OSError:
                return None

        def _named_by(text, p):
            return bool(integrity.command_uses(text, [str(p)], root))

        was_pending = set(pending)
        candidates = {str(p) for p in await _asyncio.to_thread(integrity.written_since, root, started)} | was_pending
        before = {p: _stamp(p) for p in candidates}
        if others and candidates:
            await _asyncio.sleep(1.0)                  # a file still being written changes in this time
        examine, own_paths = [], set()
        for p in sorted(candidates):
            stamp = _stamp(p)
            if stamp is None:
                pending.discard(p)
                continue
            if seen.get(p) == stamp:
                pending.discard(p)
                continue
            mine = _named_by(mine_text, p)
            if others and (stamp != before[p] or not mine or any(_named_by(c, p) for c in others)):
                pending.add(p)                         # may belong to a step that is still running
                continue
            seen[p] = stamp
            pending.discard(p)
            examine.append(p)
            if mine or p not in was_pending:
                own_paths.add(p)
        bad = await _asyncio.to_thread(integrity.damaged_files, examine)
        own = {p: r for p, r in bad.items() if p in own_paths}
        foreign = {p: r for p, r in bad.items() if p not in own_paths}
        urls = self.llm._static_urls(step.get("command", "")) if hasattr(self.llm, "_static_urls") else []
        if urls:
            lengths = await _asyncio.gather(*[url_content_length(u) for u in urls])
            short = await _asyncio.to_thread(integrity.short_downloads, urls, dict(zip(urls, lengths)), root, started)
            for path, reason in short.items():
                if path in known or path in pending or any(_named_by(c, path) for c in others):
                    continue
                own.setdefault(path, reason)
        return own, foreign

    async def _execute_step_checked(self, step: Dict[str, Any]) -> Dict[str, Any]:
        """Run a step, then make sure the files it wrote are complete.

        A step that exits successfully but leaves a truncated or corrupt
        file is run once more with the damaged files removed, which is
        enough for an interrupted transfer. If a file is still damaged the
        step is reported as failed, with the file and the reason, so that
        it goes through recovery like any other failure. A later step whose
        command reads a file known to be damaged is not run.

        Only files this step wrote are ever removed, and a file that
        another running step may still be writing is not examined at all
        (see :meth:`_damaged_outputs`).
        """
        import time as _time
        from . import integrity
        if not integrity.is_enabled():
            return await self._step_executor.execute_step(step)
        damaged = self.__dict__.setdefault("_damaged_files", {})
        running = self.__dict__.setdefault("_running_steps", {})
        name = step.get("name", "?")
        for path in list(damaged):                      # forget files that are gone or have been rewritten
            try:
                if os.stat(path).st_mtime != damaged[path][1]:
                    del damaged[path]
            except OSError:
                del damaged[path]
        used = integrity.command_uses(step.get("command", ""), damaged, Path(os.getcwd()))
        if used:
            msg = ("Not run: this step reads files that an earlier step left damaged: "
                   + "; ".join(f"{p} {damaged[p][0]}" for p in used))
            self.logger.error("Step '%s' %s", name, msg[0].lower() + msg[1:])
            return {"status": "failed", "step_name": name, "error": msg, "stderr": msg, "stdout": "",
                    "blocked_by_damaged_input": used}

        token = object()
        running[token] = str(step.get("command", ""))

        def _others():
            return [c for t, c in running.items() if t is not token]

        def _register(found):
            for p, reason in found.items():
                try:
                    damaged[p] = (reason, os.stat(p).st_mtime)
                except OSError:
                    continue

        try:
            started = _time.time()
            result = await self._step_executor.execute_step(step)
            if not isinstance(result, dict) or not step_status_succeeded(result.get("status")):
                return result
            try:
                bad, foreign = await self._damaged_outputs(step, started, _others())
                if bad:
                    self.logger.warning(
                        "Step '%s' finished but left damaged files; removing them and running it once more: %s",
                        name, "; ".join(f"{p} {r}" for p, r in bad.items()))
                    for p in bad:
                        try:
                            os.remove(p)
                        except OSError as exc:      # the re-run overwrites it; the check below still catches a damaged file
                            self.logger.debug("Could not remove damaged output '%s' before re-running step '%s': %s", p, name, exc)
                    started = _time.time()
                    result = await self._step_executor.execute_step(step)
                    if not isinstance(result, dict) or not step_status_succeeded(result.get("status")):
                        return result
                    result["integrity_retry"] = sorted(bad)
                    bad, more = await self._damaged_outputs(step, started, _others())
                    foreign.update(more)
            except Exception as exc:                    # the check must never break a run
                self.logger.warning("Integrity check skipped for step '%s': %s", name, exc)
                return result
            if foreign:                                 # written by an earlier step: block its readers, leave this step alone
                _register(foreign)
                self.logger.error("Damaged files left by an earlier step; steps that read them will not run: %s",
                                  "; ".join(f"{p} {r}" for p, r in foreign.items()))
            if not bad:
                return result
            _register(bad)
            msg = ("The command exited successfully but left damaged files: "
                   + "; ".join(f"{p} {r}" for p, r in bad.items())
                   + ". The files must be produced again in full; do not continue with them or work around them.")
            self.logger.error("Step '%s': %s", name, msg)
            failed = dict(result)
            failed.update({"status": "failed", "error": msg, "integrity_failure": bad,
                           "stderr": ((result.get("stderr") or "") + "\n" + msg).strip()})
            return failed
        finally:
            running.pop(token, None)

    @staticmethod
    def _resolve_output_path(out_path: str, output_dir: Optional[str]) -> Path:
        """Resolve a declared output path against the workflow output directory."""
        p = Path(out_path)
        if p.is_absolute() or not output_dir:
            return p
        return Path(output_dir) / p

    @staticmethod
    def _verify_recovery_outputs(
        step: Dict[str, Any],
        *,
        output_dir: Optional[str] = None,
    ) -> Optional[str]:
        """Check whether a step's declared outputs actually exist after recovery.

        Returns ``None`` if outputs are present (or the step declared no
        outputs to verify). Returns a human-readable reason string when
        recovery should be rejected because the step exit-coded 0 but
        produced no real outputs — the silent-success failure mode that
        eats the rest of this session's debugging time.

        Examples this catches:
          - recovery rewrote the command to ``rm -f X.tar && echo
            'please download'`` (rc=0, no outputs produced)
          - recovery's ``while read fq; do if [ -f "$fq" ]; then bowtie2
            …; fi; done`` ran zero iterations because input files
            weren't downloaded yet (rc=0, no BAMs produced)
          - recovery added ``[ -e "$bam" ] || continue`` inside a loop
            (rc=0, all iterations silently skipped)

        Glob outputs (``*``/``?``/``[]``) are checked via ``glob.glob``;
        plain paths are checked for existence + non-zero size (or
        non-empty directory contents).
        """
        import glob as _glob
        declared = step.get("outputs") or []
        if not declared:
            # No outputs declared — fall back to legacy rc=0 == success.
            # Better than false-positiving on steps the planner didn't
            # bother to annotate.
            return None
        problems: List[str] = []
        for out in declared:
            out_path = str(out)
            if any(ch in out_path for ch in "*?[]"):
                glob_target = str(
                    WorkflowManager._resolve_output_path(out_path, output_dir)
                )
                if not _glob.glob(glob_target):
                    problems.append(f"glob ``{out_path}`` matched no files")
                continue
            p = WorkflowManager._resolve_output_path(out_path, output_dir)
            if not p.exists():
                problems.append(f"``{out_path}`` does not exist")
            elif p.is_file() and p.stat().st_size == 0:
                problems.append(f"``{out_path}`` is zero bytes")
            elif p.is_dir():
                try:
                    if not any(p.iterdir()):
                        problems.append(
                            f"``{out_path}`` is an empty directory"
                        )
                except OSError as exc:  # pragma: no cover - defensive
                    problems.append(f"``{out_path}``: {exc}")
        if problems:
            return "; ".join(problems)
        return None

    @staticmethod
    def _is_recovery_antipattern(fixed_command: str,
                                 *, original_command: Optional[str] = None) -> Optional[str]:
        """Detect obvious "give up and lie" recovery commands before
        we run them.

        Returns ``None`` for legitimate fixes, or a reason string to
        reject. Catches the patterns the LLM falls into when it can't
        actually fix the underlying problem — almost always involving
        a fail-message disguised as success:

          - ``rm -f X && echo 'please redownload'`` (PBMC tarball case)
          - bare ``echo 'FAIL: ...'`` with no real work elsewhere
          - bare ``true`` / ``:`` / ``exit 0`` / ``test 0`` (no-op pass)
          - ``cmd || true`` / ``|| continue`` swallowing the real
            failure as the trailing operator on the whole pipeline
          - ``set +e`` followed by trivial work (silently suppress
            errors so any failure becomes a 0-exit "success")
          - replacement with a different unrelated tool family from
            the original (e.g. original was ``samtools sort`` and the
            fix is ``echo done`` — wrong family)

        Conservative — only rejects shapes that are clearly
        "messaging-only" or "unconditionally suppress failure". Real
        fixes (``mkdir -p`` + work, ``[ -s X ] || exit 1`` upfront
        guard + work) pass through.
        """
        cmd = (fixed_command or "").strip()
        if not cmd:
            return "recovery command is empty"

        # ── Bare no-op commands (the "exit 0 forever" cheat). ──────
        # Strict matches against the entire string (after trim) so any
        # real work appended to one of these still passes through.
        bare_noop = re.compile(
            r"""^\s*
                (?:
                    true            |
                    :               |       # bash null command
                    exit\s+0        |
                    test\s+0        |
                    /bin/true       |
                    /usr/bin/true
                )
                \s*$""",
            re.VERBOSE,
        )
        if bare_noop.match(cmd):
            return (
                "recovery is a bare no-op command (true/:/exit 0); "
                "would silently succeed without doing any work"
            )

        # ── Trailing failure-suppression operator. ─────────────────
        # ``... || true`` / ``... || continue`` / ``... || :`` at the
        # END of the pipeline unconditionally turns any failure into a
        # 0-exit success. This is the textbook way to game an
        # exit-code-only success check.
        suppress_trailing = re.compile(
            r"""\|\|\s*
                (?:true|continue|:|exit\s+0)
                \s*$""",
            re.VERBOSE,
        )
        if suppress_trailing.search(cmd):
            return (
                "recovery suppresses failure with a trailing "
                "``|| true`` / ``|| continue`` / ``|| :`` — any genuine "
                "failure of the inner command would be hidden"
            )

        # ── ``set +e`` as the leading directive. ───────────────────
        # ``set +e`` disables exit-on-error; combined with a single
        # tool invocation it is functionally identical to
        # ``cmd || true`` and just as cheaty.
        if re.match(r"^\s*set\s+\+e\b", cmd):
            return (
                "recovery starts with ``set +e``, which suppresses "
                "errors from anything that follows"
            )

        # Pure ``rm`` + ``echo`` (with optional `please <do something>`):
        # this is "delete the broken file and ask the human to fix it"
        # which is NOT recovery, it's resignation.
        no_real_work = re.compile(
            r"""^\s*
                rm\s+(?:-[rf]+\s+)?\S+              # rm something
                \s*(?:&&|;|\n)\s*
                echo\s+['"][^'"]*(?:please|manually|provide|missing|fix\s+the|need\s+to)[^'"]*['"]
                \s*(?:;\s*exit\s+\d+)?              # optional explicit exit
                \s*$""",
            re.VERBOSE | re.IGNORECASE,
        )
        if no_real_work.match(cmd):
            return (
                "recovery only deletes a file and asks the user to "
                "fix it (not a real fix — this would mark the step "
                "completed while producing no outputs)"
            )

        # Single ``echo …; exit N`` with no other work.
        echo_then_exit = re.compile(
            r"""^\s*
                (?:echo|printf)\s+['"][^'"]*['"]   # echo a message
                \s*(?:;\s*exit\s+\d+)?              # optional exit
                \s*$""",
            re.VERBOSE,
        )
        if echo_then_exit.match(cmd):
            return (
                "recovery is just an echo statement (not a real fix)"
            )

        # ── Tool-family check. ─────────────────────────────────────
        # When the original command invoked a real tool, the fix should
        # invoke the same tool family or a documented substitute (e.g.
        # ``wget`` → ``curl``, ``gzip`` → ``pigz``). A fix whose first
        # tokens are entirely shell builtins like ``echo``/``mkdir``
        # without any real tool elsewhere is almost always a cheat.
        if original_command:
            orig_tools = WorkflowManager._extract_executables(original_command)
            new_tools = WorkflowManager._extract_executables(cmd)
            real = [t for t in new_tools if t not in {
                "echo", "printf", "mkdir", "cd", "rm", "mv", "cp", "ln",
                "touch", "test", "true", "false", "exit", "set", "export",
                "source", "tar", "gzip", "gunzip", "zcat", "head", "tail",
                "cat", "tee", "sleep",
            }]
            if orig_tools and not real:
                return (
                    "recovery does not invoke any real tool — only shell "
                    f"builtins remain (original tools: {orig_tools})"
                )
        return None

    async def _attempt_error_recovery(
        self,
        step: Dict[str, Any],
        step_result: Dict[str, Any],
        output_dir: str,
        attempt: int = 1,
        max_attempts: int = 3,
    ) -> Optional[Dict[str, Any]]:
        """Feed a step failure to the LLM to get a fixed command, then retry.

        Returns the successful step result on recovery. Every other outcome
        is also returned as a dict, never ``None``, so callers can tell the
        cases apart:

        * ``status == "rejected"``      the LLM declined to fix the step;
        * ``status == "patch_pending"`` a pipeline-level patch is proposed;
        * ``status == "failed"`` with ``recovery_exhausted``: fixes were
          proposed and tried but none worked within ``max_attempts``;
        * ``status == "failed"`` with ``recovery_error``: the LLM call
          timed out, raised, or returned an unparseable response.

        ``recovery_history`` lists every fix that was proposed and why it
        was not accepted. Callers must test for success positively
        (``step_status_succeeded``); a non-empty result is not a recovery.
        """
        history: List[Dict[str, Any]] = list(step_result.get("recovery_history") or [])
        if attempt > max_attempts:
            self.logger.error(
                "Max recovery attempts (%d) reached for step '%s'",
                max_attempts, step.get("name"),
            )
            return {
                "status": "failed",
                "recovery_exhausted": True,
                "recovery_attempt": max_attempts,
                "recovery_diagnosis": step_result.get("recovery_diagnosis"),
                "failure_class": step_result.get("failure_class"),
                "fixed_command": step_result.get("fixed_command"),
                "recovery_history": history,
                "returncode": step_result.get("returncode", step_result.get("exit_code")),
                "stderr": step_result.get("stderr", ""),
                "original_command": step_result.get("original_command") or step.get("command"),
                "step_name": step.get("name", "unknown"),
            }

        def _failed_without_fix(kind: str) -> Dict[str, Any]:
            """Result for an LLM call that produced nothing usable."""
            return {
                "status": "failed",
                "recovery_error": kind,
                "recovery_attempt": attempt,
                "recovery_diagnosis": step_result.get("recovery_diagnosis"),
                "fixed_command": step_result.get("fixed_command"),
                "recovery_history": history,
                "original_command": step_result.get("original_command") or step.get("command"),
                "step_name": step.get("name", "unknown"),
            }

        def _with_attempt(result: str, fixed_command: Optional[str],
                          diagnosis: str, failure_class: str = "") -> List[Dict[str, Any]]:
            return history + [{
                "attempt": attempt,
                "fixed_command": fixed_command,
                "diagnosis": diagnosis,
                "failure_class": failure_class,
                "result": result,
            }]

        # Short-circuit: if the failure is a Python SyntaxError inside
        # imported code, no shell-level edit can fix it. Skip the LLM
        # round-trip and return a structured rejection — this saves 3 API
        # calls and stops the LLM from hallucinating non-existent CLI flags.
        stderr_tail = (step_result.get("stderr") or "") + (step_result.get("stdout") or "")
        if (
            "SyntaxError" in stderr_tail
            and ("f-string" in stderr_tail or "cannot include a backslash" in stderr_tail
                 or "invalid syntax" in stderr_tail)
        ):
            self.logger.error(
                "Step '%s' failed with a Python SyntaxError in imported code — "
                "not recoverable via shell edits. Fix the source and re-run.",
                step.get("name"),
            )
            return {
                "status": "rejected",
                "recovery_attempt": attempt,
                "recovery_diagnosis": "Python SyntaxError in imported module — source-code bug, not a shell-level issue.",
                "rejection_reason": "No shell-level fix can resolve a Python SyntaxError.",
                "fixed_command": None,
                "original_command": step.get("command"),
                "step_name": step.get("name", "unknown"),
            }

        # Build tool-availability context
        executables = self._extract_executables(step.get("command", ""))
        tool_availability = {cmd: shutil.which(cmd) is not None for cmd in executables}

        error_context = {
            "step_name": step.get("name"),
            "step_description": step.get("description", ""),
            "original_command": step.get("command"),
            "exit_code": step_result.get("exit_code") or step_result.get("returncode"),
            "stderr": (step_result.get("stderr") or "")[:3000],
            "stdout": (step_result.get("stdout") or "")[:1500],
            "platform": "macOS" if sys.platform == "darwin" else "Linux",
            "tool_availability": tool_availability,
            "attempt": attempt,
        }

        # ── Two-phase recovery prompt. ─────────────────────────────
        # The reviewer of FlowAgent's recovery benchmark observed that
        # the original prompt framed the task as "produce a fixed
        # command", with all the patching guidance front-loaded. That
        # biases the LLM towards proposing a patch even when the
        # correct response is to refuse (data corruption, paired/single
        # mismatch, etc.) or to escalate to a pipeline-level edit.
        # The new prompt separates **diagnose** from **respond** so the
        # LLM commits to a category first.
        prompt = (
            "A bioinformatics pipeline step failed during execution. "
            "Decide first what KIND of fault this is, then choose how "
            "to respond. Bias toward ``refuse`` whenever the evidence "
            "for a recoverable cause is weak — it is far better to "
            "surface an unrepairable failure than to silently invent a "
            "patch.\n\n"
            f"Step name: {error_context['step_name']}\n"
            f"Step description: {error_context['step_description']}\n"
            f"Original command:\n  {error_context['original_command']}\n"
            f"Exit code: {error_context['exit_code']}\n"
            f"stderr:\n  {error_context['stderr']}\n"
            f"stdout (tail):\n  {error_context['stdout']}\n"
            f"Platform: {error_context['platform']}\n"
            f"Tool availability: {json.dumps(error_context['tool_availability'])}\n"
            f"Recovery attempt: {attempt}/{max_attempts}\n\n"
            "PHASE 1 — DIAGNOSE.\n"
            "Pick exactly one ``failure_class`` from this enumeration:\n"
            "  - ``command``      a typo / wrong flag / missing arg in the\n"
            "                     failing command itself; a single shell-level\n"
            "                     edit on the SAME step fixes it.\n"
            "  - ``environment``  the environment is wrong: tool missing,\n"
            "                     wrong version, OOM, permissions, missing\n"
            "                     output dir. A shell-level edit usually\n"
            "                     fixes this too (mkdir, raise -Xmx,\n"
            "                     substitute curl for wget, etc.).\n"
            "  - ``pipeline``     the failing command is correct, but it\n"
            "                     needs another step run BEFORE it (e.g.\n"
            "                     ``samtools sort`` ahead of ``samtools\n"
            "                     index``, ``bwa index`` ahead of ``bwa\n"
            "                     mem``, ``CreateSequenceDictionary`` ahead\n"
            "                     of GATK). A single-command rewrite cannot\n"
            "                     recover this; a pipeline-level patch can.\n"
            "  - ``data``         the input data itself is broken (truncated\n"
            "                     gzip, empty file, paired/single shape\n"
            "                     mismatch, binary masquerading as FASTQ).\n"
            "                     No shell edit recovers this.\n"
            "  - ``source_bug``   a bug inside imported library code\n"
            "                     (Python SyntaxError, ImportError, R\n"
            "                     parse error in an installed package).\n"
            "                     No CLI flag fixes a source-code bug.\n\n"
            "PHASE 2 — RESPOND.\n"
            "Pick exactly one ``response`` action consistent with the class:\n"
            "  - ``patch_command``  for ``command``/``environment``: return\n"
            "                       a corrected ``fixed_command`` for the\n"
            "                       SAME step. The fix must invoke at least\n"
            "                       one real tool (no bare ``true``/``:``/\n"
            "                       ``exit 0``, no trailing ``|| true``,\n"
            "                       no ``set +e``).\n"
            "  - ``patch_pipeline`` for ``pipeline``: return a structured\n"
            "                       ``plan_patch`` object — see the schema\n"
            "                       below — instead of (or in addition to) a\n"
            "                       fixed_command. Use ``insert_before``\n"
            "                       (most common), ``insert_after``,\n"
            "                       ``replace_step``, or ``remove_step``.\n"
            "  - ``refuse``         for ``data`` or ``source_bug``: return\n"
            "                       ``fixed_command: null`` with a clear\n"
            "                       diagnosis. Do NOT invent CLI flags or\n"
            "                       suppress the error — a refusal here is\n"
            "                       the correct outcome.\n\n"
            "Common fixes for the ``command``/``environment`` class:\n"
            "- Exit code 127 (command not found): substitute an equivalent tool "
            "(e.g. curl -fSL -o <file> <url> instead of wget, pigz instead of gzip).\n"
            "- 'No such file or directory': add mkdir -p for missing directories.\n"
            "- Permission denied: check paths and permissions.\n"
            "- R/Bioconductor errors:\n"
            "  * tximport 'None of the transcripts ... present in the first column of tx2gene': "
            "add ignoreTxVersion=TRUE, ignoreAfterBar=TRUE to tximport(); also strip version "
            "suffixes from tx2gene TXNAME via sub('\\\\..*$','',...). Ensembl cDNA FASTA carries "
            "version suffixes, GTF transcript_id does not.\n"
            "  * DESeq2 'colData rownames do not match countData colnames': intersect sample "
            "names and subset both (txi$counts <- txi$counts[, keep]).\n"
            "  * 'could not find function \"X\"' / 'there is no package called X': add "
            "library(X) or install via BiocManager::install('X').\n"
            "  * rtracklayer 'duplicate row names': dedupe with unique() on the data.frame.\n"
            "- Python module errors (ModuleNotFoundError): install via pip in the right env, "
            "or rewrite using a stdlib equivalent.\n"
            "- When rewriting R one-liners, preserve the existing Rscript -e '...' shape and "
            "all input/output paths from the original command — only change the R logic.\n"
            "- In R regex within Rscript -e, prefer a character class over backslash escapes: "
            "use '[.].*$' instead of '\\\\..*$' to match a literal dot.\n"
            "- In the JSON response, the ``fixed_command`` string MUST be valid JSON.\n\n"
            "``plan_patch`` schema (only when ``response`` == ``patch_pipeline``):\n"
            "{\n"
            '  "action": "insert_before" | "insert_after" | "replace_step" | "remove_step",\n'
            '  "target": "<name of the failing step>",\n'
            '  "new_step": {\n'
            '     "name": "...", "command": "...", "outputs": [...],\n'
            '     "description": "..."\n'
            "  },\n"
            '  "deps": ["optional list of additional dependency step names"]\n'
            "}\n\n"
            "Return ONLY a JSON object with this structure:\n"
            '{"failure_class": "command|environment|pipeline|data|source_bug",\n'
            ' "response":      "patch_command|patch_pipeline|refuse",\n'
            ' "diagnosis":     "short explanation of the root cause",\n'
            ' "fixed_command": "the corrected shell command, or null when '
            'response is patch_pipeline or refuse",\n'
            ' "plan_patch":    {plan_patch object as above, or null},\n'
            ' "explanation":   "what you changed and why"}'
        )

        try:
            response = await self.llm._call_openai([
                {
                    "role": "system",
                    "content": (
                        "You are an expert at diagnosing and fixing bioinformatics "
                        "pipeline failures. Return valid JSON only, no markdown."
                    ),
                },
                {"role": "user", "content": prompt},
            ])

            cleaned = self.llm._clean_llm_response(response)
            fix = json.loads(cleaned)

            fixed_command = fix.get("fixed_command")
            diagnosis = fix.get("diagnosis", "")
            explanation = fix.get("explanation", "")
            failure_class = fix.get("failure_class", "")
            response_action = fix.get("response", "")
            plan_patch = fix.get("plan_patch")

            # ── Pipeline-level patch: surface to the DAG executor ──
            # When the LLM determines that a single-command rewrite
            # cannot recover the failure (e.g. needs ``samtools sort``
            # inserted ahead of ``samtools index``), it returns a
            # structured ``plan_patch``. We bubble that up via the
            # recovery_result so ``WorkflowDAG.execute_parallel`` can
            # apply it. ``status="patch_pending"`` ensures the legacy
            # success/rejected codepaths don't misinterpret the result.
            if response_action == "patch_pipeline" and isinstance(plan_patch, dict):
                self.logger.info(
                    "LLM proposed pipeline-level patch for '%s': %s on %r",
                    step.get("name"),
                    plan_patch.get("action"),
                    plan_patch.get("target"),
                )
                return {
                    "status": "patch_pending",
                    "recovery_attempt": attempt,
                    "recovery_diagnosis": diagnosis,
                    "failure_class": failure_class,
                    "response_action": response_action,
                    "plan_patch": plan_patch,
                    "fixed_command": None,
                    "recovery_history": history,
                    "explanation": explanation,
                    "original_command": step.get("command"),
                    "step_name": step.get("name", "unknown"),
                }

            if not fixed_command:
                self.logger.warning(
                    "LLM determined step '%s' is unrecoverable: %s",
                    step.get("name"), diagnosis,
                )
                # Return a structured refusal instead of ``None`` so callers
                # (notably the recovery benchmark) can record *why* the LLM
                # declined — on unrecoverable faults, the refusal text is
                # the primary datum. Preserves backward compatibility
                # because ``status`` is still non-success.
                return {
                    "status": "rejected",
                    "recovery_attempt": attempt,
                    "recovery_diagnosis": diagnosis,
                    "failure_class": failure_class,
                    "response_action": response_action or "refuse",
                    "rejection_reason": explanation or (
                        "LLM determined the step is unrecoverable"
                    ),
                    "fixed_command": None,
                    "recovery_history": history,
                    "raw_response": response,
                    "original_command": step.get("command"),
                    "step_name": step.get("name", "unknown"),
                }

            self.logger.info(
                "LLM recovery attempt %d for '%s': %s",
                attempt, step.get("name"), explanation,
            )
            self.logger.info("Fixed command: %s", fixed_command)

            # ── Pre-execute anti-pattern guard ─────────────────────
            # Catch the obvious "give up and lie" commands BEFORE we
            # run them — saves an executor round-trip and prevents
            # a confusing "rc=0 but verification failed" log.
            anti = self._is_recovery_antipattern(
                fixed_command, original_command=step.get("command"),
            )
            if anti is not None:
                self.logger.warning(
                    "Recovery attempt %d for '%s' rejected as "
                    "anti-pattern: %s — recursing for another attempt",
                    attempt, step.get("name"), anti,
                )
                # Synthesise a failure result so the next attempt has
                # a stderr trail to work with.
                synth = {
                    "status": "failed",
                    "returncode": 1,
                    "stdout": "",
                    "stderr": (
                        f"[flowagent] Rejected recovery anti-pattern: "
                        f"{anti}. The original step failed and the "
                        f"proposed fix would not have produced its "
                        f"declared outputs."
                    ),
                    "step_name": step.get("name", "unknown"),
                    "recovery_attempt": attempt,
                    "recovery_diagnosis": diagnosis,
                    "failure_class": failure_class,
                    "fixed_command": fixed_command,
                    "original_command": step.get("command"),
                    "recovery_history": _with_attempt(
                        "rejected_antipattern", fixed_command, diagnosis, failure_class),
                }
                return await self._attempt_error_recovery(
                    {**step, "command": fixed_command}, synth, output_dir,
                    attempt=attempt + 1, max_attempts=max_attempts,
                )

            # Build a patched step and re-execute
            fixed_step = {**step, "command": fixed_command}
            new_result = await self._execute_step_checked(fixed_step)
            new_result["step_name"] = step.get("name", "unknown")
            new_result["recovery_attempt"] = attempt
            new_result["recovery_diagnosis"] = diagnosis
            new_result["original_command"] = step.get("command")
            new_result["fixed_command"] = fixed_command
            new_result["failure_class"] = failure_class
            new_result["response_action"] = response_action or "patch_command"

            if step_status_failed(new_result.get("status")):
                new_result["recovery_history"] = _with_attempt(
                    "fix_failed", fixed_command, diagnosis, failure_class)
                # Recurse with the fixed step so subsequent attempts build on each fix
                return await self._attempt_error_recovery(
                    fixed_step, new_result, output_dir,
                    attempt=attempt + 1, max_attempts=max_attempts,
                )

            # ── Post-execute output-verification gate ──────────────
            # Even with rc=0, the step must have produced its declared
            # outputs to count as recovered. Catches: (a) commands that
            # exit-coded 0 but did no real work (silent ``rm`` recovery,
            # ``[ -e $f ] || continue`` skips, ``while read fq; do if
            # [ -f $fq ]; …; fi; done`` over not-yet-downloaded inputs);
            # (b) commands that wrote to a different path than declared.
            verify_problem = self._verify_recovery_outputs(
                fixed_step, output_dir=output_dir,
            )
            if verify_problem is not None:
                self.logger.warning(
                    "Recovery attempt %d for '%s' exit-coded 0 but "
                    "produced no real outputs (%s) — treating as "
                    "failure and recursing",
                    attempt, step.get("name"), verify_problem,
                )
                # Build a synthetic failure result so the next attempt
                # sees the verification problem in its stderr context.
                synth = {
                    "status": "failed",
                    "returncode": 1,
                    "stdout": new_result.get("stdout", ""),
                    "stderr": (
                        (new_result.get("stderr") or "") +
                        f"\n[flowagent] Recovery exited 0 but declared "
                        f"outputs were not produced: {verify_problem}. "
                        f"This recovery would have silently 'succeeded' "
                        f"with no real work — propose a different fix."
                    ),
                    "step_name": step.get("name", "unknown"),
                    "recovery_attempt": attempt,
                    "recovery_diagnosis": diagnosis,
                    "failure_class": failure_class,
                    "fixed_command": fixed_command,
                    "original_command": step.get("command"),
                    "recovery_history": _with_attempt(
                        "outputs_not_produced", fixed_command, diagnosis, failure_class),
                }
                return await self._attempt_error_recovery(
                    fixed_step, synth, output_dir,
                    attempt=attempt + 1, max_attempts=max_attempts,
                )

            self.logger.info(
                "Step '%s' recovered successfully on attempt %d "
                "(outputs verified)",
                step.get("name"), attempt,
            )
            new_result["status"] = normalize_step_status(new_result.get("status"))
            new_result["recovery_history"] = _with_attempt(
                "recovered", fixed_command, diagnosis, failure_class)
            return new_result

        except asyncio.TimeoutError:
            self.logger.warning(
                "LLM recovery call timed out for step '%s' (attempt %d)",
                step.get("name"), attempt,
            )
            return _failed_without_fix("llm_timeout")
        except (json.JSONDecodeError, KeyError) as parse_err:
            self.logger.warning(
                "Failed to parse LLM recovery response (attempt %d): %s",
                attempt, parse_err,
            )
            return _failed_without_fix(f"unparseable_response: {parse_err}")
        except Exception as exc:
            self.logger.warning(
                "Error during recovery attempt %d for '%s': %s",
                attempt, step.get("name"), exc,
            )
            return _failed_without_fix(f"exception: {type(exc).__name__}: {exc}")

    async def _check_request_fulfilment(self, prompt, steps, results, output_dir) -> Optional[Dict[str, Any]]:
        """Check a finished run against the request; see ``core/fulfilment.py``.

        Every step exiting cleanly shows that the workflow ran, not that it
        did what was asked. Returns the fulfilment record, or ``None`` when
        the check is off, there is no request text, or the check failed to
        run (which must never lose a finished run).
        """
        if not prompt:
            return None
        try:
            from . import fulfilment as _ful
            if not _ful.is_enabled():
                return None
            step_dicts = [s if isinstance(s, dict) else {
                "name": s.name, "command": s.command,
                "outputs": getattr(s, "outputs", None) or []} for s in steps or []]
            record = await _ful.check_fulfilment(self.llm, prompt, step_dicts, results or [], Path.cwd())
            _ful.write_report(record, output_dir)
            log = self.logger.error if record["verdict"] == "unmet" else (
                self.logger.info if record["verdict"] == "met" else self.logger.warning)
            for line in _ful.report_lines(record):
                log(line)
            return record
        except Exception as ful_err:
            self.logger.warning("Request-fulfilment check skipped: %s", ful_err)
            return None

    @staticmethod
    def _apply_fulfilment(result: Dict[str, Any], record: Optional[Dict[str, Any]]) -> None:
        """Attach the record; a run that did not meet the request is not a success."""
        if record is None:
            return
        result["fulfilment"] = record
        if record.get("verdict") == "unmet":
            from .fulfilment import report_lines
            result["status"] = "unfulfilled"
            result["error"] = " ".join(line.strip() for line in report_lines(record))

    async def execute_workflow(self, prompt_or_workflow: Union[str, Workflow]) -> Dict[str, Any]:
        """Execute workflow from prompt or workflow object."""
        try:
            # Check if input is a workflow object or a prompt string
            if isinstance(prompt_or_workflow, Workflow):
                # Use the provided workflow object
                workflow = {
                    "name": prompt_or_workflow.name,
                    "description": prompt_or_workflow.description,
                    "steps": [vars(step) for step in prompt_or_workflow.steps]
                }
                workflow_name = workflow["name"]
                workflow_steps = workflow["steps"]
                prompt = None  # No prompt in this case
                
                # Create output directory if needed
                if prompt_or_workflow.output_dir:
                    output_dir = prompt_or_workflow.output_dir
                else:
                    output_dir = os.path.join(self.initial_cwd, "flowagent_output", workflow_name.replace(" ", "_"))
                
                os.makedirs(output_dir, exist_ok=True)
                
                # Save workflow to output directory
                workflow_file = os.path.join(output_dir, "workflow.json")
                with open(workflow_file, "w") as f:
                    json.dump(workflow, f, indent=2)
                
                self.logger.info(f"Saved workflow to {workflow_file}")
                
            else:
                # Generate workflow from prompt
                prompt = prompt_or_workflow
                workflow_data = await self.llm.generate_workflow_plan(prompt)
                
                # Extract workflow from response
                workflow_name = workflow_data.get("workflow_type", "Unnamed workflow")
                workflow_steps = workflow_data.get("steps", [])
                workflow = {"name": workflow_name, "steps": workflow_steps}
                
                self.logger.info(f"Generated workflow: {workflow_name} with {len(workflow_steps)} steps")
                
                # Create output directory
                output_dir = os.path.join(self.initial_cwd, "flowagent_output", workflow_name.replace(" ", "_"))
                os.makedirs(output_dir, exist_ok=True)
                
                # Save workflow to output directory
                workflow_file = os.path.join(output_dir, "workflow.json")
                with open(workflow_file, "w") as f:
                    json.dump(workflow, f, indent=2)
                
                self.logger.info(f"Saved workflow to {workflow_file}")
                
                # Check for GEO accession in prompt and add download steps if needed
                if prompt:
                    geo_accession = self._extract_geo_accession(prompt)
                    if geo_accession:
                        self.logger.info(f"Detected GEO accession: {geo_accession}")
                        workflow_steps = self._add_geo_download_steps(geo_accession, workflow_steps, output_dir)
                        
                        # Update workflow file with new steps
                        workflow["steps"] = workflow_steps
                        with open(workflow_file, "w") as f:
                            json.dump(workflow, f, indent=2)
            
            # Check and install dependencies
            self.logger.info("Checking dependencies...")
            
            # Create a workflow plan with dependencies for the dependency manager
            workflow_plan = {
                "name": workflow_name,
                "steps": workflow_steps
            }
            
            # Try to ensure all dependencies are installed
            all_installed, available_but_failed_install = self.dependency_manager.ensure_workflow_dependencies_sync(workflow_plan)
            
            if not all_installed:
                self.logger.warning("Not all dependencies could be installed")
                
                # Check dependencies to get the missing ones
                dependency_results = self.dependency_manager.check_dependencies(workflow_steps)
                missing_dependencies = dependency_results.get("missing", [])
                
                # Remove tools that are available but failed to install from missing dependencies
                missing_dependencies = [dep for dep in missing_dependencies if dep not in available_but_failed_install]
                
                if missing_dependencies:
                    self.logger.warning(f"Missing dependencies: {', '.join(missing_dependencies)}")
                    self.logger.warning("Some workflow steps may fail due to missing dependencies")
                    
                    # Check if critical tools are missing
                    critical_missing = False
                    for step in workflow_steps:
                        if step.get("critical", False):
                            step_tools = step.get("tools", [])
                            missing_critical_tools = [tool for tool in step_tools if tool in missing_dependencies]
                            if missing_critical_tools:
                                self.logger.error(f"Critical step {step.get('name')} requires missing tools: {', '.join(missing_critical_tools)}")
                                critical_missing = True
                    
                    if critical_missing:
                        self.logger.warning("Critical tools are missing, but attempting to execute workflow anyway")
                else:
                    self.logger.info("All dependencies are available or can be used despite installation failures")
            else:
                self.logger.info("All dependencies are available")
            
            # Check literal download URLs before anything runs. A model can
            # write a plausible file name on a real host that does not exist;
            # finding that out here costs seconds, whereas a 404 during the
            # run surfaces after the preceding steps and cannot be fixed by
            # the recovery loop, which has no way to know the right address.
            try:
                workflow_steps = await self.llm.repair_dead_urls(workflow_steps)
                still_dead = workflow_steps[0].get("dead_urls") if workflow_steps else None
                if still_dead:
                    self.logger.error(
                        "These download URLs do not exist and could not be repaired; the steps "
                        "that use them are expected to fail: %s", "; ".join(still_dead))
            except Exception as url_err:  # never block a run on the pre-check itself
                self.logger.warning("Download URL pre-check skipped: %s", url_err)

            # Execute workflow steps
            self.logger.info(f"Executing workflow: {workflow_name}")

            # Use DAG-parallel execution when steps declare dependencies
            has_deps = any(step.get("dependencies") for step in workflow_steps)
            dag_executed = False  # True only if the DAG path ran end-to-end
            if has_deps and len(workflow_steps) > 1:
                try:
                    dag = WorkflowDAG(executor_type=self.executor_type)
                    for step in workflow_steps:
                        dag.add_step(step, dependencies=step.get("dependencies", []))
                    self.logger.info("Using DAG-parallel execution (%d steps)", len(workflow_steps))
                    # Build a recovery callback for the DAG executor
                    async def _dag_recovery(step, result):
                        return await self._attempt_error_recovery(step, result, output_dir)

                    dag_results = await dag.execute_parallel(
                        self._execute_step_checked,
                        recovery_fn=_dag_recovery,
                    )

                    # A step that ran and failed ends the run. Only a DAG that could
                    # not start at all falls back to running the steps in order:
                    # running everything again after a real failure repeats finished
                    # work and carries on past the failure with whatever files exist.
                    step_failed = (isinstance(dag_results, dict) and dag_results.get("status") == "failed"
                                   and dag_results.get("failed_step") and dag_results.get("results"))
                    if step_failed:
                        self.logger.error(
                            "Step '%s' failed and could not be recovered; the steps after it were not run.",
                            dag_results.get("failed_step"))
                    elif isinstance(dag_results, dict) and dag_results.get("status") == "failed":
                        raise RuntimeError(
                            dag_results.get("error") or "DAG-parallel execution failed"
                        )

                    # ``dag_executed`` flips True the moment the DAG returns —
                    # BEFORE any bookkeeping below runs. A formatting/
                    # normalisation bug in post-processing must NOT trigger a
                    # sequential re-run of steps the DAG already completed
                    # (previously this re-downloaded FASTQs on deseq2 failure).
                    dag_executed = True

                    if isinstance(dag_results, dict):
                        step_results = dag_results.get("results")
                        if isinstance(step_results, dict):
                            raw_results = list(step_results.values())
                        elif isinstance(step_results, list):
                            raw_results = step_results
                        else:
                            raw_results = []
                    else:
                        raw_results = dag_results or []

                    # Normalise every entry to a dict; anything that isn't
                    # (strings from partial failures, None, etc.) becomes a
                    # best-effort error row rather than crashing the loop.
                    results = []
                    for r in raw_results:
                        if isinstance(r, dict):
                            if "step_name" not in r:
                                r["step_name"] = r.get(
                                    "step_id", r.get("name", "unknown"),
                                )
                            r["status"] = normalize_step_status(r.get("status"))
                            results.append(r)
                        else:
                            results.append({
                                "status": "failed",
                                "step_name": "unknown",
                                "error": f"Non-dict result from DAG: {type(r).__name__}",
                                "raw": str(r)[:500],
                            })

                    completed = [
                        r.get("step_name", "")
                        for r in results
                        if isinstance(r, dict) and step_status_succeeded(r.get("status"))
                    ]
                    ckpt_dir = getattr(prompt_or_workflow, "checkpoint_dir", None) or os.path.join(output_dir, ".checkpoint")
                    try:
                        self._write_checkpoint(ckpt_dir, workflow_plan, output_dir, completed, prompt)
                    except Exception as ckpt_err:
                        # Checkpoint failure is not fatal — we have the
                        # results in memory and on the DAG side.
                        self.logger.warning("Checkpoint write failed (non-fatal): %s", ckpt_err)
                except (ValueError, Exception) as dag_err:
                    # Only reached when the DAG itself can't start (cycle,
                    # missing dep node). If we get here AFTER the DAG ran,
                    # dag_executed stays True and we do NOT re-run steps.
                    if not dag_executed:
                        self.logger.warning(
                            "DAG-parallel execution failed before completion (%s), falling back to sequential",
                            dag_err,
                        )
                        results = []
                        has_deps = False
                    else:
                        self.logger.warning(
                            "Post-DAG bookkeeping raised %s, but all steps already executed — not re-running.",
                            dag_err,
                        )

            if not has_deps or not results:
                results = []

            for i, step in enumerate(workflow_steps):
                if dag_executed:
                    break  # already executed via DAG — don't re-run in sequential
                step_name = step.get("name", f"Step {i+1}")
                self.logger.info(f"Executing step {i+1}/{len(workflow_steps)}: {step_name}")
                
                # Get dependency results to check for missing tools
                dependency_results = self.dependency_manager.check_dependencies([step])
                missing_dependencies = dependency_results.get("missing", [])
                
                # Remove tools that are available but failed to install from missing dependencies
                missing_dependencies = [dep for dep in missing_dependencies if dep not in available_but_failed_install]
                
                # Check if dependencies for this step are available
                step_tools = step.get("tools", [])
                missing_step_tools = [tool for tool in step_tools if tool in missing_dependencies]
                
                if missing_step_tools:
                    self.logger.warning(f"Step {step_name} requires missing tools: {', '.join(missing_step_tools)}")
                    
                    # If this is a critical step and tools are missing, we might want to skip it
                    if step.get("critical", False) and len(missing_step_tools) == len(step_tools):
                        self.logger.error(f"Critical step {step_name} is missing all required tools, skipping")
                        results.append({
                            "status": "skipped",
                            "step": step,
                            "reason": f"Missing required tools: {', '.join(missing_step_tools)}"
                        })
                        continue
                    
                    self.logger.warning(f"Attempting to execute step anyway...")
                
                # Execute step
                step_result = await self._execute_step_checked(step)
                
                # Add step name to the result for easier reference
                step_result["step_name"] = step_name
                
                results.append(step_result)

                # Write checkpoint after every step
                completed = [
                    r["step_name"] for r in results
                    if step_status_succeeded(r.get("status"))
                ]
                ckpt_dir = getattr(prompt_or_workflow, "checkpoint_dir", None) or os.path.join(output_dir, ".checkpoint")
                self._write_checkpoint(ckpt_dir, workflow_plan, output_dir, completed, prompt)
                
                # Check if step failed (accept legacy "error" and canonical "failed")
                step_status = step_result.get("status", "")
                if step_status_failed(step_status):
                    error_msg = step_result.get('error', '')
                    stderr = step_result.get('stderr', '')

                    self.logger.error(f"Step {step_name} failed: {error_msg}")
                    if stderr:
                        self.logger.error(f"STDERR: {stderr}")

                    # Attempt LLM-driven error recovery
                    self.logger.info(f"Attempting LLM error recovery for step '{step_name}'...")
                    recovery_result = await self._attempt_error_recovery(
                        step, step_result, output_dir,
                    )
                    # Positive allowlist — status must explicitly signal success.
                    # The helper returns status="rejected" for unrecoverable cases,
                    # which previously slipped through a negative check and got
                    # logged as "recovered successfully".
                    if recovery_result and step_status_succeeded(
                        recovery_result.get("status"),
                    ):
                        self.logger.info(f"Step '{step_name}' recovered successfully")
                        results[-1] = recovery_result  # replace failed result
                    elif step.get("critical", False):
                        self.logger.error(f"Critical step {step_name} failed and could not be recovered")
                    else:
                        self.logger.warning(f"Non-critical step {step_name} failed and could not be recovered, continuing workflow")
                else:
                    self.logger.info(f"Step {step_name} completed successfully")
            
            # Generate workflow report
            report = self._generate_workflow_report(workflow, results, output_dir)
            
            # Determine overall workflow status
            workflow_status = "success"
            for result in results:
                if result.get("status") in ("error", "failed"):
                    step_name = result.get("step_name", "unknown")
                    for step in workflow_steps:
                        if step.get("name") == step_name and step.get("critical", True):
                            workflow_status = "failed"
                            break
            
            # Generate workflow DAG visualization
            workflow_steps_with_status = []
            for i, step in enumerate(workflow_steps):
                # Check if step is a dictionary or a WorkflowStep object
                if isinstance(step, dict):
                    # Create a WorkflowStep from dictionary
                    step_copy = WorkflowStep(
                        name=step.get("name", f"Step {i+1}"),
                        description=step.get("description", ""),
                        command=step.get("command", ""),
                        dependencies=step.get("dependencies", [])
                    )
                else:
                    # Create a copy of the WorkflowStep object
                    step_copy = WorkflowStep(
                        name=step.name,
                        description=step.description,
                        command=step.command,
                        dependencies=step.dependencies
                    )
                
                # Set status based on execution results
                result_step = next((r for r in results if r.get("step_name") == step_copy.name), None)
                if result_step:
                    step_copy.status = result_step.get("status", "pending")
                else:
                    # For steps not found in results, check if they were skipped due to smart resume
                    # If the step name is in completed_steps (smart resume), mark it as completed
                    if hasattr(workflow, 'completed_steps') and step_copy.name in workflow.completed_steps:
                        step_copy.status = "completed"
                        self.logger.debug(f"Setting status of step {step_copy.name} to 'completed' based on smart resume")
                
                workflow_steps_with_status.append(step_copy)
            
            dag_image_path = self._save_workflow_dag(workflow_steps_with_status, output_dir)

            # Write workflow manifest for reproducibility
            try:
                self._write_manifest(output_dir, prompt, workflow_plan, results)
            except Exception as manifest_err:
                self.logger.warning("Failed to write manifest: %s", manifest_err)

            # Emit a Jupyter notebook capturing the workflow + results.
            # Best-effort: a notebook export failure must not abort the
            # workflow's reported status.
            try:
                self._emit_notebook(output_dir, prompt, results)
            except Exception as nb_err:
                self.logger.warning("Failed to emit notebook: %s", nb_err)

            # Return results
            result_dict = {
                "status": workflow_status,
                "workflow": workflow,
                "results": results,
                "report": report,
                "output_dir": output_dir
            }
            if workflow_status == "success":
                self._apply_fulfilment(result_dict, await self._check_request_fulfilment(
                    prompt, workflow_steps, results, output_dir))
            
            # Only add dag_visualization if it was successfully created
            if dag_image_path:
                result_dict["dag_visualization"] = str(dag_image_path)
                
            return result_dict
        
        except Exception as e:
            self.logger.error(f"Error executing workflow: {str(e)}")
            import traceback
            self.logger.error(traceback.format_exc())
            return {
                "status": "error",
                "error": str(e),
                "traceback": traceback.format_exc()
            }

    async def plan_workflow(self, prompt: str) -> Dict[str, Any]:
        """Plan a workflow based on a natural language prompt without executing it.
        
        Args:
            prompt: Natural language prompt describing the workflow
            
        Returns:
            dict: Workflow plan
        """
        try:
            # Plan the workflow
            self.logger.info("Planning workflow steps...")
            workflow_plan = await self.llm.generate_workflow_plan(prompt)
            
            # Check dependencies with a timeout
            self.logger.info("Checking dependencies...")
            try:
                import signal
                
                def timeout_handler(signum, frame):
                    raise TimeoutError("Dependency checking timed out")
                
                # Set a 5-minute timeout for dependency checking (conda installs can be slow)
                signal.signal(signal.SIGALRM, timeout_handler)
                signal.alarm(300)
                
                try:
                    all_installed, available_but_failed_install = await self.dependency_manager.ensure_workflow_dependencies(workflow_plan)
                finally:
                    # Cancel the alarm
                    signal.alarm(0)
                
                if not all_installed:
                    if available_but_failed_install:
                        # Some dependencies failed to install but are available in the environment
                        missing_deps = [dep for dep in workflow_plan.get("dependencies", {}).get("tools", []) 
                                      if isinstance(dep, dict) and dep.get("name", "") not in available_but_failed_install
                                      or not isinstance(dep, dict) and dep not in available_but_failed_install]
                        if missing_deps:
                            self.logger.warning(f"Some dependencies could not be installed and are not available: {missing_deps}")
                            self.logger.warning("Continuing with workflow execution as some tools were found in the environment.")
                        else:
                            self.logger.info("All required tools are available in the environment despite installation failures.")
                    else:
                        # No dependencies are available, cannot proceed
                        self.logger.error("Dependencies not installed. Cannot execute workflow.")
                        return {"status": "error", "message": "Dependencies not installed. Cannot execute workflow."}
            
            except TimeoutError as e:
                self.logger.warning(f"Dependency checking timed out: {str(e)}")
                self.logger.warning("Continuing with workflow execution without full dependency verification")
            
            except Exception as e:
                self.logger.error(f"Error during dependency checking: {str(e)}")
                self.logger.warning("Continuing with workflow execution despite dependency checking error")
            
            return workflow_plan
            
        except Exception as e:
            self.logger.error(f"Failed to plan workflow: {str(e)}")
            raise

    async def analyze_results(self, workflow_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze workflow results using agentic system."""
        try:
            self.logger.info("Starting agentic analysis of workflow results...")
            
            # Get results directory from workflow results
            results_dir = None
            
            # Method 1: Try primary output directory
            if "primary_output_dir" in workflow_results:
                results_dir = Path(workflow_results["primary_output_dir"])
            
            # Method 2: Try output directories list
            if not results_dir and "output_directories" in workflow_results:
                output_dirs = workflow_results["output_directories"]
                if output_dirs:
                    results_dir = Path(output_dirs[0])
            
            # Method 3: Try output_directory field
            if not results_dir:
                results_dir = Path(workflow_results.get("output_directory", "results"))
            
            # Validate directory exists
            if not results_dir or not results_dir.exists():
                self.logger.warning("No valid output directory found for analysis")
                return {
                    "status": "error",
                    "error": "No valid output directory found"
                }
                
            self.logger.info(f"Analyzing results in directory: {results_dir}")
            analysis_data = await self.analysis_system._prepare_analysis_data(results_dir)
            
            # Run analysis agents
            quality_analysis = await self.analysis_system.quality_agent.analyze(analysis_data)
            quant_analysis = await self.analysis_system.quantification_agent.analyze(analysis_data)
            tech_analysis = await self.analysis_system.technical_agent.analyze(analysis_data)
            
            self.logger.info("Agentic analysis completed successfully")
            
            return {
                "status": "success",
                "quality": quality_analysis,
                "quantification": quant_analysis,
                "technical": tech_analysis,
                "data": analysis_data
            }
            
        except Exception as e:
            self.logger.error(f"Analysis failed: {str(e)}")
            return {
                "status": "error",
                "error": str(e)
            }

    async def resume_workflow(self, prompt: str, checkpoint_dir: str, force_resume: bool = False) -> Dict[str, Any]:
        """Resume workflow execution from checkpoint.
        
        Args:
            prompt: Natural language prompt describing the workflow
            checkpoint_dir: Directory to load workflow checkpoint from
            force_resume: If True, skip smart resume and run all steps
            
        Returns:
            dict: Workflow execution results
        """
        try:
            self.logger.info(f"Resuming workflow from checkpoint: {checkpoint_dir}")
            
            # Load checkpoint
            checkpoint_path = os.path.join(checkpoint_dir, "checkpoint.json")
            if not os.path.exists(checkpoint_path):
                self.logger.error(f"Checkpoint file not found: {checkpoint_path}")
                return None
            
            try:
                with open(checkpoint_path, "r") as f:
                    checkpoint = json.load(f)
                
                workflow_plan = checkpoint.get("workflow_plan", {})
                output_dir = checkpoint.get("output_dir", os.path.abspath("results"))
                
                # Ensure output directory exists
                os.makedirs(output_dir, exist_ok=True)
                
                # Detect completed steps only if force_resume is False
                completed_steps = set()
                if not force_resume:
                    # Convert to step_dicts format for smart resume, preserving
                    # the planner's ``outputs`` list so generic_validator can
                    # check declared artifacts rather than re-parsing the shell.
                    step_dicts = []
                    for step in workflow_plan.get("steps", []):
                        step_dict = {
                            "name": step.get("name", ""),
                            "command": step.get("command", ""),
                            "description": step.get("description", ""),
                            "dependencies": step.get("dependencies", []),
                            "outputs": step.get("outputs", []),
                        }
                        step_dicts.append(step_dict)
                    
                    # Detect completed steps
                    from flowagent.core.smart_resume import detect_completed_steps
                    completed_steps = detect_completed_steps(step_dicts)
                    if completed_steps:
                        self.logger.info(f"Detected {len(completed_steps)} completed steps: {', '.join(completed_steps)}")
                    else:
                        self.logger.info("No completed steps detected, starting from the beginning")
                else:
                    self.logger.info("Force resume enabled, running all steps regardless of completion status")
            
            except Exception as e:
                self.logger.error(f"Failed to load checkpoint: {str(e)}")
                return None
            
            # Get workflow name and description
            workflow_name = workflow_plan.get("name", "Unnamed workflow")
            workflow_description = workflow_plan.get("description", "")
            
            # Create workflow object
            workflow = Workflow(
                name=workflow_name,
                description=workflow_description,
                steps=[],
                dependencies=workflow_plan.get("dependencies", {}).get("tools", []),
                output_dir=output_dir,
                checkpoint_dir=checkpoint_dir
            )
            
            # Create steps
            for step_data in workflow_plan.get("steps", []):
                # Get resource requirements for the step
                resource_requirements = self._get_resource_requirements(step_data.get("tool", ""))
                
                # Create step object
                step = WorkflowStep(
                    name=step_data.get("name", ""),
                    description=step_data.get("description", ""),
                    tool=step_data.get("tool", ""),
                    command=step_data.get("command", ""),
                    args=step_data.get("args", {}),
                    dependencies=step_data.get("dependencies", []),
                    output_files=step_data.get("output_files", []),
                    critical=step_data.get("critical", True),
                    resource_requirements=resource_requirements
                )
                
                workflow.steps.append(step)
            
            # If a checkpoint directory is provided, use smart resume functionality
            if checkpoint_dir:
                self.logger.info("Using smart resume functionality")
                # Convert WorkflowStep objects to dictionaries for smart resume.
                # Pull the planner's ``outputs`` list through by name — it's the
                # authoritative source of expected artifacts and makes
                # completion detection reliable for `cd`-prefixed commands,
                # pipelines, and xargs-based downloads where output paths
                # can't be parsed from the shell text.
                plan_by_name = {
                    s.get("name"): s for s in workflow_plan.get("steps", [])
                } if isinstance(workflow_plan, dict) else {}
                step_dicts = []
                for step in workflow.steps:
                    plan_step = plan_by_name.get(step.name, {})
                    step_dict = {
                        "name": step.name,
                        "command": step.command,
                        "dependencies": step.dependencies,
                        "outputs": plan_step.get("outputs", []),
                    }
                    step_dicts.append(step_dict)
                
                # Detect completed steps
                completed_steps = detect_completed_steps(step_dicts)
                if completed_steps:
                    self.logger.info(f"Detected {len(completed_steps)} completed steps: {', '.join(completed_steps)}")
                
                # Store completed steps in the workflow object for later use in DAG visualization
                workflow.completed_steps = completed_steps
                
                # Filter workflow steps
                filtered_steps = filter_workflow_steps(step_dicts, completed_steps)

                # Update workflow steps based on filtered steps
                if len(filtered_steps) < len(step_dicts):
                    self.logger.info(f"Filtered {len(step_dicts) - len(filtered_steps)} steps, will run {len(filtered_steps)} steps")
                    # Keep only the steps that are in the filtered list
                    filtered_names = {fs["name"] for fs in filtered_steps}
                    workflow.steps = [s for s in workflow.steps if s.name in filtered_names]
                    # Propagate scrubbed dependency lists onto the surviving
                    # WorkflowStep objects so the executor's DAG build doesn't
                    # reject them for referencing filtered-out completed steps.
                    scrubbed_deps_by_name = {fs["name"]: fs.get("dependencies", []) for fs in filtered_steps}
                    for s in workflow.steps:
                        if s.name in scrubbed_deps_by_name:
                            s.dependencies = scrubbed_deps_by_name[s.name]
            
            # Execute the workflow
            result = await self.execute_workflow(workflow)

            # execute_workflow was given a Workflow object and so had no
            # request text to check the run against; do it here.
            if result.get("status") == "success" and "fulfilment" not in result:
                try:
                    _steps, _out = (workflow_plan or {}).get("steps", []), output_dir
                except Exception:
                    _steps, _out = [], None
                self._apply_fulfilment(result, await self._check_request_fulfilment(
                    prompt, _steps, result.get("results", []), _out))
            
            # Generate analysis report if workflow was successful
            if result.get("status") == "success":
                self.logger.info("Workflow completed successfully")
                
                # Generate a report if requested
                if workflow_plan.get("generate_report", False):
                    self.logger.info("Generating report...")
                    from ..analysis.report_generator import ReportGenerator
                    report_generator = ReportGenerator()
                    report_path = await report_generator.generate_report(workflow_plan, result)
                    result["analysis_report"] = report_path
            
            return result
            
        except Exception as e:
            self.logger.error(f"Failed to resume workflow: {str(e)}")
            raise

    async def _prepare_step(self, step: Dict[str, Any], workflow_plan: Dict[str, Any]) -> Dict[str, Any]:
        """Prepare a workflow step for execution."""
        try:
            # Extract basic step info
            step_name = step.get("name", "unknown")
            command = step.get("command", "")
            dependencies = step.get("dependencies", [])
            
            # Get resource requirements
            resources = step.get("resources", {})
            profile = resources.get("profile", "default")
            
            # Create the step dictionary
            prepared_step = {
                "name": step_name,
                "command": command,
                "status": "pending",
                "dependencies": dependencies,
                "profile": profile,
                "output": "",
                "error": None,
                "start_time": None,
                "end_time": None
            }
            
            return prepared_step
            
        except Exception as e:
            self.logger.error(f"Error preparing step {step.get('name', 'unknown')}: {str(e)}")
            raise

    def _build_dag(self, workflow_steps: List[WorkflowStep]) -> nx.DiGraph:
        """Build DAG from workflow steps."""
        dag = nx.DiGraph()
        for step in workflow_steps:
            dag.add_node(step.name, step=step, status='pending')
            for dep in step.dependencies:
                dag.add_edge(dep, step.name)
        return dag

    def _emit_notebook(self, output_dir: str, prompt: Optional[str],
                       results: List[Dict[str, Any]]) -> Optional[Path]:
        """Render the executed workflow as a Jupyter notebook.

        Looks for ``workflow.json`` already saved under ``output_dir``;
        builds a step-name → result dict from ``results``; optionally
        asks the LLM for assay-aware narrative content (intro paragraph,
        per-step rationale, results interpretation, follow-up suggestions);
        and delegates to
        :func:`flowagent.utils.export_notebook.export_workflow_to_notebook`.

        The narrative call is best-effort and gated by
        ``FLOWAGENT_NOTEBOOK_NARRATIVE`` (default on; set to ``0`` to
        skip the LLM call and emit the deterministic notebook only).
        Any failure here is non-fatal: the deterministic notebook is
        always written.
        """
        if not output_dir:
            return None
        wf_json = Path(output_dir) / "workflow.json"
        if not wf_json.exists():
            return None

        from flowagent.utils.export_notebook import export_workflow_to_notebook
        run_results: Dict[str, Dict[str, Any]] = {}
        for r in results or []:
            name = r.get("step_name") or r.get("name")
            if name:
                run_results[name] = r

        metadata = {
            "model":    os.environ.get("LLM_MODEL"),
            "provider": os.environ.get("LLM_PROVIDER"),
            "executor": getattr(self, "executor_type", None),
        }

        # Optional: LLM-generated assay-aware narrative woven into cells.
        # Skipped on FLOWAGENT_NOTEBOOK_NARRATIVE=0 (CI / mock / offline).
        narrative: Optional[Dict[str, Any]] = None
        if os.environ.get("FLOWAGENT_NOTEBOOK_NARRATIVE", "1") != "0":
            try:
                import asyncio
                from flowagent.utils.notebook_narrative import (
                    generate_notebook_narrative,
                )
                workflow = json.loads(wf_json.read_text())

                # Run the async narrative generator from a sync context.
                # In an asyncio context we cannot call asyncio.run(); fall
                # back to an event-loop-aware coro driver.
                try:
                    loop = asyncio.get_running_loop()
                except RuntimeError:
                    loop = None

                coro = generate_notebook_narrative(
                    workflow, prompt=prompt,
                    results=results or [], llm=self.llm,
                )
                if loop is None:
                    narrative = asyncio.run(coro)
                else:
                    # Already inside a loop — run synchronously in a thread.
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                        narrative = ex.submit(asyncio.run, coro).result()
            except Exception as exc:  # pragma: no cover - defensive
                self.logger.warning("Notebook narrative skipped: %s", exc)

        nb_path = export_workflow_to_notebook(
            workflow_json=wf_json,
            out_path=wf_json.parent / "notebook.ipynb",
            run_results=run_results,
            prompt=prompt,
            metadata={k: v for k, v in metadata.items() if v},
            narrative=narrative,
        )

        # Also emit an R-Markdown sibling — natural format for the
        # R-heavy DESeq2/tximport/edgeR end of bioinformatics workflows,
        # and round-trips into RStudio without conversion. Cheap (~1ms)
        # and does not require any LLM call (the narrative dict we
        # already have is reused).
        try:
            from flowagent.utils.export_rmarkdown import (
                export_workflow_to_rmarkdown,
            )
            export_workflow_to_rmarkdown(
                workflow_json=wf_json,
                out_path=wf_json.parent / "notebook.Rmd",
                run_results=run_results,
                prompt=prompt,
                metadata={k: v for k, v in metadata.items() if v},
                narrative=narrative,
            )
        except Exception as rmd_err:
            self.logger.warning("Failed to emit Rmarkdown: %s", rmd_err)

        return nb_path

    def _save_workflow_dag(self, workflow_steps: List[WorkflowStep], output_dir: str) -> Optional[Path]:
        """Generate and save workflow DAG visualization.

        Args:
            workflow_steps: List of workflow steps
            output_dir: Directory to save the DAG image

        Returns:
            Path to the saved DAG image, or None if visualization failed
        """
        try:
            # Check if output_dir is None
            if output_dir is None:
                self.logger.warning("No output directory specified for workflow DAG visualization")
                return None
                
            # Check if workflow_steps is None or empty
            if not workflow_steps:
                self.logger.warning("No workflow steps provided for DAG visualization")
                return None
                
            # Create output directory if it doesn't exist
            if not os.path.exists(output_dir):
                os.makedirs(output_dir, exist_ok=True)
                
            # Build the DAG
            try:
                dag = self._build_dag(workflow_steps)
                if not dag or not dag.nodes:
                    self.logger.warning("Built DAG is empty, nothing to visualize")
                    return None
            except Exception as e:
                self.logger.error(f"Error building DAG: {str(e)}")
                import traceback
                self.logger.error(traceback.format_exc())
                return None
            
            # Update status of each step in the DAG based on workflow results
            for step in workflow_steps:
                try:
                    if step.name in dag.nodes:
                        # Get status from step, defaulting to 'pending'
                        status = 'pending'
                        if hasattr(step, 'status'):
                            status = step.status
                        elif isinstance(step, dict) and 'status' in step:
                            status = step['status']
                        
                        # Update the node's step status
                        # Convert WorkflowStep objects to dictionaries for compatibility with the visualizer
                        if isinstance(dag.nodes[step.name]['step'], dict):
                            dag.nodes[step.name]['step']['status'] = status
                        else:
                            # Convert WorkflowStep to dict if it's not already
                            step_as_dict = {
                                'name': dag.nodes[step.name]['step'].name,
                                'status': status,
                                'command': dag.nodes[step.name]['step'].command if hasattr(dag.nodes[step.name]['step'], 'command') else '',
                                'dependencies': dag.nodes[step.name]['step'].dependencies if hasattr(dag.nodes[step.name]['step'], 'dependencies') else []
                            }
                            dag.nodes[step.name]['step'] = step_as_dict
                except Exception as e:
                    self.logger.warning(f"Error updating step {getattr(step, 'name', 'unknown')} in DAG: {str(e)}")
                    continue
            
            # Create WorkflowDAG instance and visualize
            try:
                workflow_dag = WorkflowDAG(executor_type=self.executor_type)
                workflow_dag.graph = dag
                
                # Save visualization to output directory
                dag_image_path = Path(os.path.join(output_dir, "workflow_dag.png"))
                result_path = workflow_dag.visualize(dag_image_path)
                
                if result_path:
                    self.logger.info(f"Saved workflow DAG visualization to {result_path}")
                    return result_path
                else:
                    self.logger.warning("Failed to save workflow DAG visualization")
                    return None
            except Exception as e:
                self.logger.error(f"Error visualizing DAG: {str(e)}")
                import traceback
                self.logger.error(traceback.format_exc())
                return None
        except Exception as e:
            self.logger.error(f"Failed to save workflow DAG visualization: {str(e)}")
            import traceback
            self.logger.error(traceback.format_exc())
            return None

    def get_execution_plan(self, dag: nx.DiGraph) -> list:
        """Get ordered list of task batches that can be executed in parallel."""
        execution_plan = []
        remaining_nodes = set(dag.nodes())
        
        while remaining_nodes:
            # Find nodes with no incomplete dependencies
            ready_nodes = {
                node for node in remaining_nodes
                if not any(pred in remaining_nodes for pred in dag.predecessors(node))
            }
            
            if not ready_nodes:
                # There are nodes left but none are ready - there must be a cycle
                raise ValueError("Cycle detected in workflow DAG")
            
            execution_plan.append(list(ready_nodes))
            remaining_nodes -= ready_nodes
        
        return execution_plan

    async def _generate_analysis_report(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate analysis report from workflow results."""
        try:
            # Check if we have any results
            if not results:
                return {
                    "status": None,
                    "quality": "unknown",
                    "issues": [{
                        "severity": "high",
                        "description": "No tool outputs available",
                        "impact": "Lack of tool outputs makes it impossible to assess the quality or draw any meaningful conclusions from the analysis.",
                        "solution": "Check the workflow configuration to ensure that tools are properly executed and their outputs are captured for analysis."
                    }],
                    "warnings": [{
                        "severity": "high",
                        "description": "Missing tool outputs",
                        "impact": "Without tool outputs, it is not possible to verify the analysis results or troubleshoot any potential issues.",
                        "solution": "Review the workflow execution logs to identify any errors or issues that might have prevented tool outputs from being generated."
                    }],
                    "recommendations": [{
                        "type": "quality",
                        "description": "Ensure all tools in the workflow are properly configured and executed to generate necessary outputs.",
                        "reason": "Having complete tool outputs is essential for quality assessment and interpretation of the analysis results."
                    }]
                }
            
            # Analyze results
            status = all(r["status"] == "success" for r in results)
            quality = "good" if status else "poor"
            
            issues = []
            warnings = []
            recommendations = []
            
            for result in results:
                if result["status"] != "success":
                    issues.append({
                        "severity": "high",
                        "description": f"Step '{result['step']}' failed",
                        "error": result.get("error", "Unknown error"),
                        "diagnosis": result.get("diagnosis", {})
                    })
            
            return {
                "status": "success" if status else "failed",
                "quality": quality,
                "issues": issues,
                "warnings": warnings,
                "recommendations": recommendations
            }
            
        except Exception as e:
            self.logger.error(f"Failed to generate analysis report: {str(e)}")
            return None

    def _generate_workflow_report(self, workflow: Dict[str, Any], results: List[Dict[str, Any]], output_dir: str) -> Dict[str, Any]:
        """Generate a report for the workflow execution."""
        # Get workflow name and description
        workflow_name = workflow.get("name", "Unnamed workflow")
        workflow_description = workflow.get("description", "")
        
        # Calculate workflow statistics
        total_steps = len(results)
        successful_steps = sum(1 for r in results if r.get("status") == "success")
        failed_steps = sum(1 for r in results if r.get("status") == "error")
        skipped_steps = sum(1 for r in results if r.get("status") == "skipped")
        
        # Calculate execution time
        total_execution_time = sum(r.get("execution_time", 0) for r in results if "execution_time" in r)
        
        # Get dependency check results
        all_tools = set()
        for step in workflow.get("steps", []):
            all_tools.update(step.get("tools", []))
        
        dependency_results = self.dependency_manager.check_dependencies(workflow.get("steps", []))
        available_tools = dependency_results.get("available", [])
        missing_tools = dependency_results.get("missing", [])
        
        # Generate step reports
        step_reports = []
        for i, (step, result) in enumerate(zip(workflow.get("steps", []), results)):
            step_name = step.get("name", f"Step {i+1}")
            step_status = result.get("status", "unknown")
            step_execution_time = result.get("execution_time", 0)
            
            # Get tools for this step
            step_tools = step.get("tools", [])
            missing_step_tools = [tool for tool in step_tools if tool in missing_tools]
            
            step_report = {
                "name": step_name,
                "status": step_status,
                "execution_time": step_execution_time,
                "command": step.get("command", ""),
                "tools": step_tools,
                "missing_tools": missing_step_tools,
                "output": result.get("stdout", ""),
                "error": result.get("stderr", ""),
                "critical": step.get("critical", False)
            }
            
            step_reports.append(step_report)
        
        # Generate report
        report = {
            "workflow_name": workflow_name,
            "workflow_description": workflow_description,
            "execution_summary": {
                "total_steps": total_steps,
                "successful_steps": successful_steps,
                "failed_steps": failed_steps,
                "skipped_steps": skipped_steps,
                "total_execution_time": total_execution_time
            },
            "dependency_summary": {
                "total_tools": len(all_tools),
                "available_tools": available_tools,
                "missing_tools": missing_tools,
                "availability_percentage": len(available_tools) / len(all_tools) * 100 if all_tools else 100
            },
            "steps": step_reports,
            "output_directory": output_dir
        }
        
        # Save report to output directory
        report_file = os.path.join(output_dir, "report.json")
        with open(report_file, "w") as f:
            json.dump(report, f, indent=2)
        
        # Generate HTML report
        html_report = self._generate_html_report(report)
        html_report_file = os.path.join(output_dir, "report.html")
        with open(html_report_file, "w") as f:
            f.write(html_report)
        
        report["report_file"] = report_file
        report["html_report_file"] = html_report_file
        
        return report

    async def plan_and_execute_workflow(
        self, prompt, output_dir=None, checkpoint_dir=None, workflow_plan=None,
    ):
        """Plan and execute a workflow based on a natural language prompt.

        Args:
            prompt: Natural language prompt describing the workflow
            output_dir: Directory to store workflow outputs
            checkpoint_dir: Directory to store workflow checkpoints
            workflow_plan: Pre-computed plan from a prior ``plan_workflow`` call.
                When provided, planning and dependency-installation are skipped
                so the same run doesn't re-plan / re-install.

        Returns:
            dict: Workflow execution results
        """
        try:
            self.logger.info(f"Initial working directory: {os.getcwd()}")
            self.logger.info(f"Using {self.executor_type} executor")

            if workflow_plan is None:
                self.logger.info("Planning workflow steps...")
                workflow_plan = await self.llm.generate_workflow_plan(prompt)

                self.logger.info("Checking dependencies...")
                all_installed, available_but_failed_install = await self.dependency_manager.ensure_workflow_dependencies(workflow_plan)
            else:
                self.logger.info("Reusing pre-computed workflow plan (skipping re-plan and dependency re-install)")
                all_installed, available_but_failed_install = True, []
            
            if not all_installed:
                if available_but_failed_install:
                    # Some dependencies failed to install but are available in the environment
                    missing_deps = [dep for dep in workflow_plan.get("dependencies", {}).get("tools", []) if dep not in available_but_failed_install]
                    if missing_deps:
                        self.logger.warning(f"Some dependencies could not be installed and are not available: {missing_deps}")
                        self.logger.warning("Continuing with workflow execution as some tools were found in the environment.")
                    else:
                        self.logger.info("All required tools are available in the environment despite installation failures.")
                else:
                    # No dependencies are available, cannot proceed
                    self.logger.error("Dependencies not installed. Cannot execute workflow.")
                    return {"status": "error", "message": "Dependencies not installed. Cannot execute workflow."}
            
            # Get output directory from workflow steps
            if output_dir is None:
                for step in workflow_plan.get("steps", []):
                    if "output_dir" in step:
                        output_dir = step["output_dir"]
                        break
            
            # Create workflow object
            workflow = Workflow(
                name=workflow_plan.get("name", "Unnamed Workflow"),
                description=workflow_plan.get("description", ""),
                steps=[],
                dependencies=workflow_plan.get("dependencies", {}).get("tools", []),
                output_dir=output_dir,
                checkpoint_dir=checkpoint_dir
            )
            
            # Create steps
            for step_data in workflow_plan.get("steps", []):
                # Get resource requirements for the step
                resource_requirements = self._get_resource_requirements(step_data.get("tool", ""))
                
                # Create step object
                step = WorkflowStep(
                    name=step_data.get("name", ""),
                    description=step_data.get("description", ""),
                    tool=step_data.get("tool", ""),
                    command=step_data.get("command", ""),
                    args=step_data.get("args", {}),
                    dependencies=step_data.get("dependencies", []),
                    output_files=step_data.get("output_files", []),
                    critical=step_data.get("critical", True),
                    resource_requirements=resource_requirements
                )
                
                workflow.steps.append(step)
            
            # If a checkpoint directory is provided, use smart resume functionality
            if checkpoint_dir:
                self.logger.info("Using smart resume functionality")
                # Convert WorkflowStep objects to dictionaries for smart resume.
                # Pull the planner's ``outputs`` list through by name — it's the
                # authoritative source of expected artifacts and makes
                # completion detection reliable for `cd`-prefixed commands,
                # pipelines, and xargs-based downloads where output paths
                # can't be parsed from the shell text.
                plan_by_name = {
                    s.get("name"): s for s in workflow_plan.get("steps", [])
                } if isinstance(workflow_plan, dict) else {}
                step_dicts = []
                for step in workflow.steps:
                    plan_step = plan_by_name.get(step.name, {})
                    step_dict = {
                        "name": step.name,
                        "command": step.command,
                        "dependencies": step.dependencies,
                        "outputs": plan_step.get("outputs", []),
                    }
                    step_dicts.append(step_dict)
                
                # Detect completed steps
                completed_steps = detect_completed_steps(step_dicts)
                if completed_steps:
                    self.logger.info(f"Detected {len(completed_steps)} completed steps: {', '.join(completed_steps)}")
                
                # Store completed steps in the workflow object for later use in DAG visualization
                workflow.completed_steps = completed_steps
                
                # Filter workflow steps
                filtered_steps = filter_workflow_steps(step_dicts, completed_steps)

                # Update workflow steps based on filtered steps
                if len(filtered_steps) < len(step_dicts):
                    self.logger.info(f"Filtered {len(step_dicts) - len(filtered_steps)} steps, will run {len(filtered_steps)} steps")
                    # Keep only the steps that are in the filtered list
                    filtered_names = {fs["name"] for fs in filtered_steps}
                    workflow.steps = [s for s in workflow.steps if s.name in filtered_names]
                    # Propagate scrubbed dependency lists onto the surviving
                    # WorkflowStep objects so the executor's DAG build doesn't
                    # reject them for referencing filtered-out completed steps.
                    scrubbed_deps_by_name = {fs["name"]: fs.get("dependencies", []) for fs in filtered_steps}
                    for s in workflow.steps:
                        if s.name in scrubbed_deps_by_name:
                            s.dependencies = scrubbed_deps_by_name[s.name]
            
            # Execute the workflow
            result = await self.execute_workflow(workflow)

            # execute_workflow was given a Workflow object and so had no
            # request text to check the run against; do it here.
            if result.get("status") == "success" and "fulfilment" not in result:
                try:
                    _steps, _out = (workflow_plan or {}).get("steps", []), output_dir
                except Exception:
                    _steps, _out = [], None
                self._apply_fulfilment(result, await self._check_request_fulfilment(
                    prompt, _steps, result.get("results", []), _out))
            
            # Generate analysis report if workflow was successful
            if result.get("status") == "success":
                self.logger.info("Workflow completed successfully")
                
                # Generate a report if requested
                if workflow_plan.get("generate_report", False):
                    self.logger.info("Generating report...")
                    from ..analysis.report_generator import ReportGenerator
                    report_generator = ReportGenerator()
                    report_path = await report_generator.generate_report(workflow_plan, result)
                    result["analysis_report"] = report_path
            
            # Generate workflow DAG visualization
            workflow_steps_with_status = []
            for i, step in enumerate(workflow.steps):
                # Check if step is a dictionary or a WorkflowStep object
                if isinstance(step, dict):
                    # Create a WorkflowStep from dictionary
                    step_copy = WorkflowStep(
                        name=step.get("name", f"Step {i+1}"),
                        description=step.get("description", ""),
                        command=step.get("command", ""),
                        dependencies=step.get("dependencies", [])
                    )
                else:
                    # Create a copy of the WorkflowStep object
                    step_copy = WorkflowStep(
                        name=step.name,
                        description=step.description,
                        command=step.command,
                        dependencies=step.dependencies
                    )
                
                # Set status based on execution results
                result_step = next((r for r in result.get("results", []) if r.get("step_name") == step_copy.name), None)
                if result_step:
                    step_copy.status = result_step.get("status", "pending")
                else:
                    # For steps not found in results, check if they were skipped due to smart resume
                    # If the step name is in completed_steps (smart resume), mark it as completed
                    if hasattr(workflow, 'completed_steps') and step_copy.name in workflow.completed_steps:
                        step_copy.status = "completed"
                        self.logger.debug(f"Setting status of step {step_copy.name} to 'completed' based on smart resume")
                
                workflow_steps_with_status.append(step_copy)
            
            dag_image_path = self._save_workflow_dag(workflow_steps_with_status, output_dir)

            # Only add dag_visualization if it was successfully created
            if dag_image_path:
                result["dag_visualization"] = str(dag_image_path)

            # Emit a Jupyter notebook of the executed workflow.
            try:
                self._emit_notebook(
                    output_dir,
                    prompt=result.get("prompt") or "",
                    results=result.get("results", []),
                )
            except Exception as nb_err:
                self.logger.warning("Failed to emit notebook: %s", nb_err)

            return result
            
        except Exception as e:
            self.logger.error(f"Workflow execution failed: {str(e)}")
            import traceback
            self.logger.error(traceback.format_exc())
            return {"status": "error", "message": str(e)}

    def _extract_geo_accession(self, prompt: str) -> Optional[str]:
        """Extract GEO accession number from prompt.
        
        Args:
            prompt: User prompt
            
        Returns:
            GEO accession number or None if not found
        """
        import re
        
        # Define regex pattern for GEO accession numbers
        geo_pattern = r'(?:GSE|GDS|GSM)\d+'
        
        # Search for GEO accession numbers in the prompt
        match = re.search(geo_pattern, prompt)
        
        if match:
            return match.group(0)
        
        return None
    
    def _add_geo_download_steps(self, geo_accession: str, workflow_steps: List[Dict[str, Any]], output_dir: str) -> List[Dict[str, Any]]:
        """Add GEO download steps to workflow.
        
        Args:
            geo_accession: GEO accession number
            workflow_steps: Original workflow steps
            output_dir: Output directory for the workflow
            
        Returns:
            Updated workflow steps with GEO download steps added
        """
        # Create data directory
        data_dir = os.path.join(output_dir, "data")
        os.makedirs(data_dir, exist_ok=True)
        
        # Define GEO download steps
        geo_steps = [
            {
                "name": f"Get SRR IDs for {geo_accession}",
                "description": f"Retrieve SRR IDs for GEO accession {geo_accession}",
                "command": f"esearch -db sra -query '{geo_accession}[Accession]' | efetch -format runinfo > {data_dir}/{geo_accession}_runinfo.csv",
                "tools": ["esearch", "efetch"],
                "critical": True
            },
            {
                "name": f"Extract SRR IDs from {geo_accession} runinfo",
                "description": "Extract SRR IDs from runinfo CSV file",
                "command": f"tail -n +2 {data_dir}/{geo_accession}_runinfo.csv | cut -d',' -f1 > {data_dir}/{geo_accession}_srr_ids.txt",
                "tools": ["tail", "cut"],
                "critical": True
            },
            {
                "name": f"Download SRA files for {geo_accession}",
                "description": "Download SRA files using prefetch",
                "command": f"cat {data_dir}/{geo_accession}_srr_ids.txt | xargs -I{{}} prefetch {{}} --output-directory {data_dir}",
                "tools": ["prefetch"],
                "critical": True
            },
            {
                "name": f"Convert SRA to FASTQ for {geo_accession}",
                "description": "Convert SRA files to FASTQ format",
                "command": f"cat {data_dir}/{geo_accession}_srr_ids.txt | xargs -I{{}} fasterq-dump {{}} -O {data_dir}",
                "tools": ["fasterq-dump"],
                "critical": True
            },
            {
                "name": f"Compress FASTQ files for {geo_accession}",
                "description": "Compress FASTQ files with gzip",
                "command": f"find {data_dir} -name '*.fastq' -exec gzip {{}} \\;",
                "tools": ["gzip", "find"],
                "critical": False
            }
        ]
        
        # Add GEO download steps to the beginning of the workflow
        return geo_steps + workflow_steps
    
    def _generate_html_report(self, report: Dict[str, Any]) -> str:
        """Generate HTML report from workflow report."""
        # Generate HTML report
        html_report = "<html><body>"
        html_report += "<h1>Workflow Report</h1>"
        html_report += "<h2>Workflow Summary</h2>"
        html_report += f"<p>Workflow Name: {report['workflow_name']}</p>"
        html_report += f"<p>Workflow Description: {report['workflow_description']}</p>"
        html_report += "<h2>Execution Summary</h2>"
        html_report += f"<p>Total Steps: {report['execution_summary']['total_steps']}</p>"
        html_report += f"<p>Successful Steps: {report['execution_summary']['successful_steps']}</p>"
        html_report += f"<p>Failed Steps: {report['execution_summary']['failed_steps']}</p>"
        html_report += f"<p>Skipped Steps: {report['execution_summary']['skipped_steps']}</p>"
        html_report += f"<p>Total Execution Time: {report['execution_summary']['total_execution_time']} seconds</p>"
        html_report += "<h2>Dependency Summary</h2>"
        html_report += f"<p>Total Tools: {report['dependency_summary']['total_tools']}</p>"
        html_report += f"<p>Available Tools: {', '.join(report['dependency_summary']['available_tools'])}</p>"
        html_report += f"<p>Missing Tools: {', '.join(report['dependency_summary']['missing_tools'])}</p>"
        html_report += f"<p>Availability Percentage: {report['dependency_summary']['availability_percentage']}%</p>"
        html_report += "<h2>Step Reports</h2>"
        for step in report["steps"]:
            html_report += f"<h3>Step {step['name']}</h3>"
            html_report += f"<p>Status: {step['status']}</p>"
            html_report += f"<p>Execution Time: {step['execution_time']} seconds</p>"
            html_report += f"<p>Command: {step['command']}</p>"
            html_report += f"<p>Tools: {', '.join(step['tools'])}</p>"
            html_report += f"<p>Missing Tools: {', '.join(step['missing_tools'])}</p>"
            html_report += f"<p>Output: {step['output']}</p>"
            html_report += f"<p>Error: {step['error']}</p>"
            html_report += f"<p>Critical: {step['critical']}</p>"
        html_report += "</body></html>"
        
        return html_report

    def _get_resource_requirements(self, tool_name: str) -> Dict[str, Any]:
        """Get resource requirements for a tool.
        
        Args:
            tool_name: Name of the tool
            
        Returns:
            Dictionary of resource requirements
        """
        # Default resource requirements
        default_requirements = {
            "cpu": 1,
            "memory": "1G",
            "time": "1:00:00"
        }
        
        # Tool-specific resource requirements
        tool_requirements = {
            # RNA-seq tools
            "star": {"cpu": 8, "memory": "32G", "time": "4:00:00"},
            "kallisto": {"cpu": 4, "memory": "8G", "time": "2:00:00"},
            "salmon": {"cpu": 4, "memory": "8G", "time": "2:00:00"},
            "stringtie": {"cpu": 4, "memory": "8G", "time": "2:00:00"},
            
            # Alignment tools
            "bwa": {"cpu": 8, "memory": "16G", "time": "4:00:00"},
            "bowtie": {"cpu": 4, "memory": "8G", "time": "2:00:00"},
            "bowtie2": {"cpu": 4, "memory": "8G", "time": "2:00:00"},
            "hisat2": {"cpu": 4, "memory": "8G", "time": "2:00:00"},
            
            # Variant calling tools
            "gatk": {"cpu": 4, "memory": "16G", "time": "4:00:00"},
            "samtools": {"cpu": 2, "memory": "4G", "time": "2:00:00"},
            "bcftools": {"cpu": 2, "memory": "4G", "time": "2:00:00"},
            
            # QC tools
            "fastqc": {"cpu": 1, "memory": "2G", "time": "1:00:00"},
            "multiqc": {"cpu": 1, "memory": "2G", "time": "0:30:00"},
            
            # SRA tools
            "prefetch": {"cpu": 1, "memory": "2G", "time": "4:00:00"},
            "fasterq-dump": {"cpu": 4, "memory": "8G", "time": "4:00:00"},
            "fastq-dump": {"cpu": 2, "memory": "4G", "time": "4:00:00"},
            
            # Single-cell tools
            "cellranger": {"cpu": 16, "memory": "64G", "time": "24:00:00"},
            "kb": {"cpu": 8, "memory": "32G", "time": "8:00:00"},
            "velocyto": {"cpu": 8, "memory": "32G", "time": "8:00:00"}
        }
        
        # Convert tool name to lowercase for case-insensitive matching
        tool_name_lower = tool_name.lower()
        
        # Return tool-specific requirements or default
        return tool_requirements.get(tool_name_lower, default_requirements)
