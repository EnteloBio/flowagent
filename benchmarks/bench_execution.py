"""Execution benchmark: do plans made with and without the dependency schema run?

For every (model, prompt, replicate) a plan is generated twice, with the
planner's dependency schema on (``LLM_DAG_AWARE=true``) and off, and each
plan is then executed for real on a tiny generated dataset. The outcomes do
not depend on dependency edges being present in the plan:

  * every step exits successfully;
  * the outputs the request asked for exist and pass content checks
    against the known content of the inputs;
  * wall-clock time of the execution.

Plans are scheduled as FlowAgent schedules them: a plan whose steps declare
dependencies runs as a graph, with independent steps in parallel; a plan
with no dependencies runs in the order the steps are listed. The recovery
loop is not used, so the outcome reflects the plan as written.

Commands run inside a macOS sandbox that denies network access and any
write outside the cell's working directory, and commands that would install
software are refused before they start.

  python bench_execution.py --reference                # hand-written solutions
  python bench_execution.py --models claude-haiku-5-5 --replicates 3
"""
from __future__ import annotations

import argparse
import asyncio
import gzip
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
from harness import exec_data  # noqa: E402
from harness.runner import load_yaml, set_provider, timestamped_dir, write_manifest  # noqa: E402
from harness.metrics import cost_usd  # noqa: E402
from bench_recovery import host_changing_reason  # noqa: E402

ARMS = {"dag_on": "true", "dag_off": "false"}
# The project environment's R is an x86 build that cannot load on this ARM machine, so a
# plan that calls Rscript would fail for a reason unrelated to the plan. A shim directory
# placed first on PATH points R and Rscript at the working system installation.
SHIM = Path("/private/tmp/flowbench_exec/_shim")
TOOL_PATH = os.pathsep.join([
    str(SHIM), str(Path(sys.executable).parent), "/opt/homebrew/Caskroom/miniconda/base/bin", "/opt/homebrew/bin",
    "/usr/local/bin", "/usr/bin", "/bin", "/usr/sbin", "/sbin"])
STEP_TIMEOUT = 300
_NETWORK = re.compile(r"(?:^|[;&|(]|\s)(?:curl|wget|aria2c|prefetch|fasterq-dump|fastq-dump|rsync|scp|ssh|ftp|sftp|git\s+clone)\b")
SANDBOX_ROOT = Path("/private/tmp/flowbench_exec")


# ── sandboxed execution ────────────────────────────────────────────
def _profile(box: Path) -> str:
    b = str(box.resolve())
    return ('(version 1)(allow default)(deny network*)(deny file-write* (subpath "/"))'
            f'(allow file-write* (subpath "{b}") (subpath "/dev"))'
            # HISAT2 and Bowtie2 wrappers create named pipes called /tmp/<pid>.inpipe1 for gzipped input
            '(allow file-write* (regex #"^/(private/)?tmp/[0-9]+\\.(inpipe|unp)[0-9]*$"))')


async def run_step(step: Dict[str, Any], box: Path) -> Dict[str, Any]:
    cmd = str(step.get("command") or "")
    reason = host_changing_reason(cmd) or (m.group(0).strip() if (m := _NETWORK.search(cmd)) else None)
    t0 = time.perf_counter()
    if not cmd.strip():
        return {"name": step.get("name"), "returncode": 0, "seconds": 0.0, "stderr": "", "blocked": None}
    if reason:
        return {"name": step.get("name"), "returncode": 126, "seconds": 0.0, "blocked": reason,
                "stderr": f"[benchmark sandbox] not run: no network access and no software can be installed ({reason!r})"}
    env = {"PATH": TOOL_PATH, "HOME": str(box / ".home"), "TMPDIR": str(box / ".tmp"), "LC_ALL": "C", "LANG": "C",
           "_JAVA_OPTIONS": f"-Djava.io.tmpdir={box / '.tmp'} -Duser.home={box / '.home'}", "MPLCONFIGDIR": str(box / ".tmp")}
    if not Path("/usr/bin/sandbox-exec").exists():
        # Plans are model-written shell commands. They are only ever run inside the
        # macOS sandbox; there is deliberately no unsandboxed fallback.
        raise RuntimeError("bench_execution needs the macOS sandbox (/usr/bin/sandbox-exec) and will not run plans without it")
    proc = await asyncio.create_subprocess_exec(
        "/usr/bin/sandbox-exec", "-p", _profile(box), "/bin/bash", "-c", cmd, cwd=str(box), env=env,
        stdin=asyncio.subprocess.DEVNULL,      # a command that reads standard input must not wait on the terminal
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=STEP_TIMEOUT)
        rc = proc.returncode
    except asyncio.TimeoutError:
        proc.kill(); await proc.wait(); rc, out, err = 124, b"", f"timed out after {STEP_TIMEOUT}s".encode()
    return {"name": step.get("name"), "returncode": rc, "seconds": round(time.perf_counter() - t0, 2), "blocked": None,
            "stderr": (err or b"").decode("utf8", "replace")[-1500:], "stdout": (out or b"").decode("utf8", "replace")[-400:]}


def schedule(steps: List[Dict[str, Any]]) -> Tuple[str, List[List[int]]]:
    """Batches of step indices, as FlowAgent's workflow manager would run them."""
    names = [s.get("name") for s in steps]
    if not any(s.get("dependencies") for s in steps):
        return "listed_order", [[i] for i in range(len(steps))]
    idx = {n: i for i, n in enumerate(names)}
    if len(idx) != len(names) or any(d not in idx for s in steps for d in (s.get("dependencies") or [])):
        return "sequential_fallback", [[i] for i in range(len(steps))]       # unknown or duplicate names: not a usable graph
    done: set = set(); remaining = set(range(len(steps))); batches = []
    while remaining:
        batch = sorted(i for i in remaining if all(idx[d] in done for d in (steps[i].get("dependencies") or [])))
        if not batch:
            return "sequential_fallback", [[i] for i in range(len(steps))]   # cycle
        batches.append(batch); done.update(batch); remaining -= set(batch)
    return "dag", batches


async def execute_plan(steps: List[Dict[str, Any]], box: Path) -> Dict[str, Any]:
    mode, batches = schedule(steps); log: List[Dict[str, Any]] = []; t0 = time.perf_counter(); failed = None
    for batch in batches:
        res = await asyncio.gather(*[run_step(steps[i], box) for i in batch])
        log += res
        bad = [r for r in res if r["returncode"] != 0]
        if bad:
            failed = bad[0]; break
    return {"mode": mode, "n_batches": len(batches), "max_width": max((len(b) for b in batches), default=0),
            "steps_run": len(log), "exec_success": failed is None and bool(steps), "exec_seconds": round(time.perf_counter() - t0, 2),
            "step_seconds_total": round(sum(r["seconds"] for r in log), 2),
            "failed_step": failed and failed["name"], "failed_stderr": failed and failed["stderr"][-600:],
            "blocked": [r["blocked"] for r in log if r.get("blocked")]}


# ── output checks ─────────────────────────────────────────────
def _tool(*args: str, cwd: Optional[Path] = None) -> Tuple[int, str]:
    try:
        p = subprocess.run(list(args), cwd=cwd and str(cwd), env={"PATH": TOOL_PATH}, capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout
    except Exception:
        return 1, ""


def _files(box: Path, *suffixes: str, outside_inputs: bool = True) -> List[Path]:
    out = []
    for p in box.rglob("*"):
        rel = p.relative_to(box).parts
        if not p.is_file() or rel[0] in (".home", ".tmp") or (outside_inputs and rel[0] in ("data", "reference")):
            continue
        if any(p.name.endswith(s) for s in suffixes): out.append(p)
    return out


def check(box: Path, name: str, arg: Any, facts: Dict[str, Any]) -> Tuple[bool, str]:
    if name == "fastqc_reports":
        n = len(_files(box, "_fastqc.zip")); return n >= arg, f"{n} FastQC archives (need {arg})"
    if name == "multiqc_report":
        n = len([p for p in _files(box, ".html") if "multiqc" in p.name.lower()]); return n >= 1, f"{n} MultiQC reports"
    if name == "kallisto_quant":
        ok = 0
        for p in _files(box, "abundance.tsv"):
            rows = [l.split("\t") for l in p.read_text().splitlines()[1:] if l.strip()]
            if len(rows) == len(facts["genes"]) and sum(float(r[3]) for r in rows) > 100: ok += 1
        return ok >= arg, f"{ok} kallisto quantifications with counts (need {arg})"
    if name == "sorted_bams":
        ok = 0
        for p in _files(box, ".bam"):
            rc, hdr = _tool("samtools", "view", "-H", str(p))
            indexed = any(Path(str(p) + e).exists() for e in (".bai", ".csi")) or Path(str(p)[:-4] + ".bai").exists()
            rc2, n = _tool("samtools", "view", "-c", "-F", "4", str(p))
            if rc == 0 and "SO:coordinate" in hdr and indexed and rc2 == 0 and int(n.strip() or 0) >= 1000: ok += 1
        return ok >= arg, f"{ok} coordinate-sorted, indexed BAMs with mapped reads (need {arg})"
    if name == "flagstat":
        n = sum("in total (QC-passed reads" in p.read_text(errors="replace")[:4000] for p in _files(box, ".txt", ".flagstat", ".stats", ".log", ".tsv")
                if p.stat().st_size < 1_000_000)
        return n >= 1, f"{n} flagstat reports"
    if name == "count_table":
        cols = set(); genes_ok = False; total = 0.0
        for p in box.rglob("*"):
            if not p.is_file() or p.stat().st_size > 2_000_000 or p.relative_to(box).parts[0] in ("data", "reference", ".home", ".tmp"): continue
            try: lines = [l for l in p.read_text(errors="replace").splitlines() if l and not l.startswith("#")]
            except Exception: continue
            if not lines or not lines[0].startswith("Geneid\t"): continue
            head = lines[0].split("\t"); rows = [l.split("\t") for l in lines[1:]]
            if {r[0] for r in rows} >= set(facts["genes"]):
                genes_ok = True; cols |= set(head[6:])
                total += sum(float(x) for r in rows for x in r[6:] if x.replace(".", "", 1).isdigit())
        return genes_ok and len(cols) >= arg and total > 0, f"count table with {len(cols)} sample columns (need {arg}), total {total:.0f}"
    if name == "vcf_snps":
        planted = sorted({p for v in facts["snps"].values() for p in v}); best = "no compressed, indexed VCF found"
        for p in _files(box, ".vcf.gz", ".bcf"):
            if not any(Path(str(p) + e).exists() for e in (".tbi", ".csi")): continue
            rc, samples = _tool("bcftools", "query", "-l", str(p)); rc2, pos = _tool("bcftools", "query", "-i", 'TYPE="snp"', "-f", "%POS\n", str(p))
            if rc or rc2: continue
            found = len(set(planted) & {int(x) for x in pos.split()}); ns = len(samples.split())
            best = f"{found}/{len(planted)} planted SNPs, {ns} sample(s) (need {arg['min_found']}, {arg['samples']})"
            if found >= arg["min_found"] and ns == arg["samples"]: return True, best
        return False, best
    if name == "trimmed_fastq":
        ok = 0
        for p in _files(box, ".fastq.gz", ".fq.gz", ".fastq", ".fq"):
            try:
                with (gzip.open(p, "rt") if p.name.endswith(".gz") else open(p)) as fh: n = sum(1 for _ in fh) // 4
            except Exception: n = 0
            if n >= 1000: ok += 1
        return ok >= arg, f"{ok} trimmed FASTQ files with reads (need {arg})"
    if name == "idxstats":
        ok = 0
        for p in _files(box, ".txt", ".tsv", ".idxstats", ".stats"):
            if p.stat().st_size > 100_000: continue
            rows = [l.split("\t") for l in p.read_text(errors="replace").splitlines() if l.strip()]
            if rows and all(len(r) == 4 for r in rows) and {r[0] for r in rows} >= set(facts["genes"]) and sum(int(r[2]) for r in rows if r[2].isdigit()) > 100: ok += 1
        return ok >= arg, f"{ok} idxstats tables (need {arg})"
    raise ValueError(f"unknown check {name}")


def run_checks(box: Path, entry: Dict[str, Any], facts: Dict[str, Any]) -> Tuple[bool, List[str]]:
    res = [check(box, k, v, facts) for c in entry["checks"] for k, v in c.items()]
    return all(ok for ok, _ in res), [("ok: " if ok else "FAIL: ") + msg for ok, msg in res]


# ── planning ──────────────────────────────────────────────────
async def make_plan(entry: Dict[str, Any], facts: Dict[str, Any], suffix: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    from flowagent.core.llm import LLMInterface
    from flowagent.core.schemas import PipelineContext
    from bench_planning import _TokenTracker, assert_model_identity
    files = [f for f in facts["files"] if f.startswith("data/")]
    ctx = PipelineContext(input_files=files, paired_end=True, organism="synthetic test organism", genome_build="test",
                          reference_fasta="reference/genome.fa" if "reference/genome.fa" in facts["files"] else "reference/transcripts.fa",
                          annotation_gtf="reference/genes.gtf" if "reference/genes.gtf" in facts["files"] else None, workflow_type="")
    llm = LLMInterface(); assert_model_identity(llm.provider); tracker = _TokenTracker(llm.provider); llm.provider = tracker
    try:
        plan = await llm.generate_workflow_plan(entry["prompt"].strip() + " " + suffix.strip(), context=ctx)
    finally:
        await llm.aclose()
    return plan, {"prompt_tokens": tracker.prompt_tokens, "completion_tokens": tracker.completion_tokens,
                  "llm_calls": tracker.call_count, "models_served": ";".join(sorted(tracker.models_served))}


async def run_cell(model_cfg: Optional[Dict[str, Any]], entry: Dict[str, Any], rep: int, arm: str, suffix: str,
                   plan_sem: asyncio.Semaphore, exec_sem: asyncio.Semaphore, reference: bool) -> Dict[str, Any]:
    row: Dict[str, Any] = {"model": model_cfg["id"] if model_cfg else "reference", "provider": model_cfg and model_cfg.get("provider"),
                           "arm": arm, "input_id": entry["id"], "replicate": rep, "error": None}
    box = Path(tempfile.mkdtemp(prefix=f"{entry['id']}_", dir=str(SANDBOX_ROOT)))
    try:
        (box / ".home").mkdir(); (box / ".tmp").mkdir()
        facts = exec_data.build(box, entry["needs"])
        if reference:
            steps = [dict(s) for s in entry["reference"]]
            if arm == "dag_off":
                for s in steps: s.pop("dependencies", None)
            usage = {"prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0, "models_served": ""}
        else:
            async with plan_sem:
                t0 = time.perf_counter(); plan, usage = await make_plan(entry, facts, suffix); row["plan_seconds"] = round(time.perf_counter() - t0, 1)
            steps = list((plan or {}).get("steps") or []); row["workflow_type"] = (plan or {}).get("workflow_type")
        row.update(usage); row["cost_usd"] = cost_usd(usage["prompt_tokens"], usage["completion_tokens"], model_cfg) if model_cfg else 0.0
        row["steps"] = [{"name": s.get("name"), "command": s.get("command"), "dependencies": s.get("dependencies") or []} for s in steps]
        row["n_steps"] = len(steps); row["n_edges"] = sum(len(s.get("dependencies") or []) for s in steps)
        async with exec_sem:
            row.update(await execute_plan(steps, box))
        ok, detail = run_checks(box, entry, facts)
        row["checks_pass"] = ok; row["check_detail"] = detail; row["valid"] = bool(row["exec_success"] and ok)
    except Exception as exc:  # a failed cell is a result, not a crash
        row["error"] = f"{type(exc).__name__}: {exc}"[:500]; row.setdefault("exec_success", False); row.setdefault("checks_pass", False); row["valid"] = False
    finally:
        shutil.rmtree(box, ignore_errors=True)
    return row


async def run_arm(arm: str, model_cfg, entries, reps: int, suffix: str, out: Path, reference: bool, concurrency: int) -> List[Dict[str, Any]]:
    os.environ["LLM_DAG_AWARE"] = ARMS[arm]
    path = out / arm / "results.jsonl"; path.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if path.exists():
        for l in path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if not r.get("error"): done[(r["input_id"], r["replicate"])] = r
    plan_sem, exec_sem = asyncio.Semaphore(concurrency), asyncio.Semaphore(max(1, concurrency // 2))
    todo = [(e, r) for e in entries for r in range(reps) if (e["id"], r) not in done]
    print(f"=== arm {arm}: {len(done)} cached, {len(todo)} to run", flush=True)

    async def one(e, r):
        row = await run_cell(model_cfg, e, r, arm, suffix, plan_sem, exec_sem, reference)
        with path.open("a") as fh: fh.write(json.dumps(row) + "\n")
        print(f"[{arm}] {row['model']:20} {e['id']:32} rep={r} steps={row.get('n_steps')} edges={row.get('n_edges')} mode={row.get('mode')} "
              f"run={'ok' if row.get('exec_success') else 'FAIL'} checks={'ok' if row.get('checks_pass') else 'FAIL'} {row.get('exec_seconds', 0)}s"
              + (f" failed_step={row.get('failed_step')}" if row.get("failed_step") else "") + (f" ERROR {row['error']}" if row.get("error") else ""), flush=True)
        return row
    rows = list(done.values()) + list(await asyncio.gather(*[one(e, r) for e, r in todo]))
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows


async def reexecute(run_dir: Path, corpus: Dict[str, Any], concurrency: int) -> None:
    """Execute the plans already stored under ``run_dir`` again, without calling a model."""
    entries = {e["id"]: e for e in corpus["prompts"]}; sem = asyncio.Semaphore(max(1, concurrency))
    for path in sorted(run_dir.glob("*/results.jsonl")):
        rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]

        async def one(row):
            entry = entries[row["input_id"]]; box = Path(tempfile.mkdtemp(prefix=f"{entry['id']}_", dir=str(SANDBOX_ROOT)))
            try:
                (box / ".home").mkdir(); (box / ".tmp").mkdir(); facts = exec_data.build(box, entry["needs"])
                async with sem: row.update(await execute_plan(row["steps"], box))
                ok, detail = run_checks(box, entry, facts); row["checks_pass"] = ok; row["check_detail"] = detail; row["valid"] = bool(row["exec_success"] and ok)
            finally:
                shutil.rmtree(box, ignore_errors=True)
        await asyncio.gather(*[one(r) for r in rows])
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{path.parent.name}: re-executed {len(rows)} plans; ran {sum(bool(r['exec_success']) for r in rows)}, valid {sum(bool(r['valid']) for r in rows)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model"); ap.add_argument("--models")
    ap.add_argument("--prompts", default=str(_HERE / "corpus" / "exec_prompts.yaml"))
    ap.add_argument("--config", default=str(_HERE / "config" / "models.yaml"))
    ap.add_argument("--replicates", type=int, default=3); ap.add_argument("--limit", type=int)
    ap.add_argument("--arms", default="dag_on,dag_off"); ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--out", default="results"); ap.add_argument("--resume")
    ap.add_argument("--reexecute", help="run directory: execute the stored plans again (no model calls) and rewrite the results")
    ap.add_argument("--reference", action="store_true", help="run the hand-written solutions instead of calling a model")
    args = ap.parse_args()
    corpus = load_yaml(Path(args.prompts)); entries = corpus["prompts"][: args.limit] if args.limit else corpus["prompts"]
    SANDBOX_ROOT.mkdir(parents=True, exist_ok=True); SHIM.mkdir(parents=True, exist_ok=True)
    for exe in ("R", "Rscript"):
        if Path(f"/usr/local/bin/{exe}").exists() and not (SHIM / exe).exists(): (SHIM / exe).symlink_to(f"/usr/local/bin/{exe}")
    if args.reexecute:
        asyncio.run(reexecute(Path(args.reexecute), corpus, args.concurrency)); return
    out = Path(args.resume) if args.resume else timestamped_dir(Path(args.out), "execution")
    ids = [m.strip() for m in (args.models or args.model or "").split(",") if m.strip()]
    if args.reference: cfgs = [None]
    else:
        reg = {m["id"]: m for m in load_yaml(Path(args.config))["models"]}; cfgs = [reg[i] for i in ids]
        if len(cfgs) != 1: sys.exit("run one model per process (--model <id>)")
    allrows = []
    for cfg in cfgs:
        if cfg: set_provider(cfg)
        for arm in [a.strip() for a in args.arms.split(",")]:
            allrows += asyncio.run(run_arm(arm, cfg, entries, 1 if args.reference else args.replicates, corpus["suffix"], out, args.reference, args.concurrency))
    write_manifest(out, benchmark="execution", models=[c for c in cfgs if c], extra={"arms": args.arms, "replicates": args.replicates, "num_inputs": len(entries), "reference": args.reference})
    for arm in ARMS:
        rs = [r for r in allrows if r["arm"] == arm]
        if rs: print(f"{arm}: ran to completion {sum(bool(r.get('exec_success')) for r in rs)}/{len(rs)}, valid outputs {sum(bool(r.get('valid')) for r in rs)}/{len(rs)}, "
                     f"median execution {sorted(r.get('exec_seconds', 0) for r in rs)[len(rs) // 2]}s, cost ${sum(r.get('cost_usd') or 0 for r in rs):.2f}")
    print("results in", out)


if __name__ == "__main__":
    main()
