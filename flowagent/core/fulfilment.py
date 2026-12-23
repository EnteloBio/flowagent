"""Did a finished run do what was asked?

A workflow whose every step exits successfully has run; it has not
necessarily done what the request asked for. A model-written script can
fall back to a default when an input it needs is absent, a step can
substitute a different tool, and an output can be produced that is
formally valid and scientifically empty. None of that changes an exit
code.

After execution, this module puts the request next to the evidence of
what happened and asks an independent reader, which did not write the
plan, to list each explicit requirement of the request and say whether
the evidence shows it was met. The evidence is gathered without any
knowledge of the assay:

* every step's command, final status, whether it had to be recovered,
  and the end of what it printed;
* for each output a step declared, whether it exists and how large it is
  (line count for small text files);
* the content of small text files and scripts that the commands
  themselves name, which is where plans record what they decided (sample
  groups, file lists, parameter files) and what a script actually did.

The verdict has three levels. ``met``: nothing contradicts the request.
``deviations``: the run differs from the request in ways that do not
invalidate the result (a successor tool, a different output path).
``unmet``: a requirement that the main result depends on was not
satisfied, so the run must not be reported as a success.

The reader is a language model and can be wrong in both directions. The
check therefore never deletes or alters results; it changes how the run
is reported and records its reasoning, with the evidence it quoted, in
the run directory. If the check itself fails, the run is reported as
unverified rather than as either outcome.

``FLOWAGENT_FULFILMENT_CHECK=false`` turns the check off.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

MAX_COMMAND_CHARS = 3500
MAX_OUTPUT_TAIL = 900
MAX_ARTEFACTS = 14
MAX_ARTEFACT_BYTES = 12_000
MAX_ARTEFACT_CHARS = 1500
_TEXT_SUFFIXES = (".json", ".tsv", ".txt", ".csv", ".list", ".yaml", ".yml", ".bed", ".narrowPeak", ".broadPeak", ".xls", ".log")
# Scripts a command names are read too: what a script did is not visible from the command that ran it.
_SCRIPT_SUFFIXES = (".R", ".r", ".py", ".sh", ".pl", ".awk", ".smk", ".nf")
_PATH_RE = re.compile(r"(?<![\w/.-])((?:[\w.-]+/)+[\w.-]+\.[A-Za-z0-9]+)")


def is_enabled() -> bool:
    return os.environ.get("FLOWAGENT_FULFILMENT_CHECK", "true").strip().lower() not in {"0", "false", "no", "off"}


def _clip(text: str, limit: int) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + f"\n... [{len(text) - limit} characters omitted] ...\n" + text[-half:]


def _describe_output(path: Path) -> str:
    if not path.exists():
        return "MISSING"
    if path.is_dir():
        n = sum(1 for p in path.rglob("*") if p.is_file())
        return f"directory, {n} file(s)"
    size = path.stat().st_size
    if size == 0:
        return "EMPTY (0 bytes)"
    if size <= 5_000_000 and path.suffix in _TEXT_SUFFIXES:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                lines = sum(1 for line in fh if line.strip() and not line.startswith("#"))
            return f"{size} bytes, {lines} data line(s)"
        except OSError:
            pass
    return f"{size} bytes"


def gather_evidence(steps: List[Dict[str, Any]], results: List[Dict[str, Any]], workdir: Path) -> Dict[str, Any]:
    """Collect what happened, with no knowledge of what kind of analysis it was."""
    workdir = Path(workdir)
    by_name = {r.get("step_name"): r for r in results or []}
    out_steps = []
    named: List[str] = []
    for step in steps or []:
        name = step.get("name", "?")
        res = by_name.get(name, {})
        command = res.get("fixed_command") or step.get("command") or ""
        outputs = {}
        for o in step.get("outputs") or []:
            if isinstance(o, str) and o and not any(c in o for c in "*?$"):
                outputs[o] = _describe_output(workdir / o)
        for m in _PATH_RE.findall(command):
            if m not in named:
                named.append(m)
        out_steps.append({
            "name": name,
            "status": res.get("status", "not run"),
            "recovered_after_failure": bool(res.get("fixed_command") or res.get("recovery_diagnosis")),
            "command": _clip(command, MAX_COMMAND_CHARS),
            "declared_outputs": outputs,
            "printed_last": _clip(((res.get("stdout") or "")[-MAX_OUTPUT_TAIL:] + "\n" + (res.get("stderr") or "")[-MAX_OUTPUT_TAIL:]).strip(), 2 * MAX_OUTPUT_TAIL),
        })
    artefacts = {}
    for rel in named:
        p = workdir / rel
        try:
            if p.is_file() and p.suffix in _TEXT_SUFFIXES + _SCRIPT_SUFFIXES and 0 < p.stat().st_size <= MAX_ARTEFACT_BYTES:
                artefacts[rel] = _clip(p.read_text(encoding="utf-8", errors="replace"), MAX_ARTEFACT_CHARS)
        except OSError:
            continue
        if len(artefacts) >= MAX_ARTEFACTS:
            break
    return {"steps": out_steps, "small_files_named_in_commands": artefacts}


def missing_outputs(evidence: Dict[str, Any]) -> List[str]:
    """Declared outputs of completed steps that are absent or empty."""
    bad = []
    for s in evidence["steps"]:
        if str(s["status"]).lower() in ("completed", "success", "recovered"):
            bad += [f"{s['name']}: {o} is {d}" for o, d in s["declared_outputs"].items() if d.startswith(("MISSING", "EMPTY"))]
    return bad


_SYSTEM = (
    "You audit whether a finished bioinformatics run did what the user asked. You did not write the plan and you "
    "must rely only on the evidence given: the commands that ran, what they printed, the outputs they declared, and "
    "small files the commands themselves wrote or read.\n\n"
    "1. List every explicit requirement in the request: the data to analyse, including any control, comparison "
    "group, reference or pairing it names; each tool or method it names; each parameter or threshold; each output.\n"
    "2. For each, decide from the evidence whether it was met. Quote the evidence. If the evidence does not show "
    "it either way, say 'unclear'; do not assume.\n"
    "3. Look for substitutions: a command that falls back to a default, reuses another file, or continues when an "
    "input the request calls for was not obtained; a different tool or input from the one requested.\n"
    "4. Give each requirement that was not met an impact. 'invalidates_result': the main result is not what was "
    "asked for, for example a comparison run without the group it should be compared against, the wrong samples, "
    "or an output that is empty or trivially small because an input was missing. 'deviation': the run differs from "
    "the request but the result still answers it, for example a maintained successor of the named tool or a "
    "different output file name.\n"
    "Do not judge scientific quality beyond what the request states, and do not penalise sensible details the "
    "request left open.\n\n"
    "Return JSON only: {\"requirements\": [{\"requirement\": str, \"status\": \"met\"|\"not_met\"|\"unclear\", "
    "\"impact\": \"invalidates_result\"|\"deviation\"|null, \"evidence\": str}], \"summary\": str}"
)


def _verdict(requirements: List[Dict[str, Any]], missing: List[str]) -> str:
    if missing or any(r.get("status") == "not_met" and r.get("impact") == "invalidates_result" for r in requirements):
        return "unmet"
    if any(r.get("status") == "not_met" for r in requirements):
        return "deviations"
    return "met"


async def check_fulfilment(llm: Any, request: str, steps: List[Dict[str, Any]], results: List[Dict[str, Any]],
                           workdir: Path) -> Dict[str, Any]:
    """Return ``{verdict, requirements, missing_outputs, summary}`` for a finished run.

    ``verdict`` is ``met``, ``deviations``, ``unmet`` or ``unverified``.
    """
    evidence = gather_evidence(steps, results, Path(workdir))
    missing = missing_outputs(evidence)
    user = "Request:\n" + (request or "").strip() + "\n\nEvidence:\n" + json.dumps(evidence, indent=1)
    try:
        reply = await llm._call_openai([{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}])
        parsed = json.loads(llm._clean_llm_response(reply or ""))
        requirements = [r for r in (parsed.get("requirements") or []) if isinstance(r, dict) and r.get("requirement")]
        summary = str(parsed.get("summary") or "")
    except Exception as exc:
        return {"verdict": "unmet" if missing else "unverified", "requirements": [], "missing_outputs": missing,
                "summary": f"The request-fulfilment check could not be completed ({type(exc).__name__}: {exc})."}
    for r in requirements:
        if r.get("status") not in ("met", "not_met", "unclear"):
            r["status"] = "unclear"
        if r.get("status") != "not_met":
            r["impact"] = None
        elif r.get("impact") not in ("invalidates_result", "deviation"):
            r["impact"] = "deviation"
    return {"verdict": _verdict(requirements, missing), "requirements": requirements, "missing_outputs": missing, "summary": summary}


def report_lines(fulfilment: Dict[str, Any]) -> List[str]:
    """Plain-language lines for the log and the run report."""
    v = fulfilment.get("verdict")
    head = {"met": "The request was met.",
            "deviations": "The run finished and answers the request, with deviations from what was asked.",
            "unmet": "The run finished, but it did NOT do what was asked. Do not use the result as it stands.",
            "unverified": "The run finished, but whether it did what was asked could not be verified."}.get(v, "")
    lines = [head]
    lines += [f"  missing output: {m}" for m in fulfilment.get("missing_outputs") or []]
    for r in fulfilment.get("requirements") or []:
        if r.get("status") == "not_met":
            tag = "NOT MET" if r.get("impact") == "invalidates_result" else "deviation"
            lines.append(f"  {tag}: {r.get('requirement')} — {r.get('evidence')}")
        elif r.get("status") == "unclear":
            lines.append(f"  unclear: {r.get('requirement')} — {r.get('evidence')}")
    if fulfilment.get("summary"):
        lines.append("  " + fulfilment["summary"])
    return lines


def write_report(fulfilment: Dict[str, Any], output_dir: Optional[Path]) -> Optional[Path]:
    if not output_dir:
        return None
    try:
        path = Path(output_dir) / "request_fulfilment.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(fulfilment, fh, indent=1)
        return path
    except OSError:
        return None
