"""Score every stored open-ended answer with a panel of independent judges.

The interpretation run stored each model's open-ended answers and had them
graded by one judge from each provider other than the answering model's (two
judges per answer). Two judges give one pairwise comparison per answer, which
is thin evidence that the scores do not depend on who is judging. This script
extends the panel to two judges per provider, so that every answer is graded
by four judges, none from the provider of the model that wrote it, and writes
one record per (answer, judge).

Existing judgements are reused; only the missing (answer, judge) pairs are
requested. Judges see exactly what the original judges saw: the question, the
rubric, the reference answer and the candidate answer.

  python rejudge_interpretation.py            # add the missing judgements
  python rejudge_interpretation.py --dry-run  # show what would be requested
"""
from __future__ import annotations

import argparse
import asyncio
import glob
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_HERE = Path(__file__).parent
sys.path.insert(0, str(_HERE)); sys.path.insert(0, str(_HERE.parent))
import bench_interpretation as bi  # noqa: E402
from harness.runner import load_yaml  # noqa: E402

R = _HERE / "results" / "rerun_2026-12"
OUT = R / "judge_agreement"
# Two judges per provider. A judge never grades a model from its own provider.
PANEL = ["gpt-6.2-sol", "gpt-5.5", "claude-opus-5-5", "claude-sonnet-5-5", "gemini-4-carbon", "gemini-4-hydrogen"]


def load_answers() -> List[Dict[str, Any]]:
    rows = []
    for f in sorted(glob.glob(str(R / "interp_*_*/interpretation/*/results.json"))):
        with open(f, encoding="utf-8") as fh:
            rows += [r for r in json.load(fh) if r["question_type"] == "open_ended"]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--concurrency", type=int, default=6)
    args = ap.parse_args()
    reg = {m["id"]: m for m in load_yaml(_HERE / "config" / "models.yaml")["models"]}
    questions = {q["id"]: q for d in load_yaml(_HERE / "config" / "interpretation_questions.yaml")["datasets"] for q in d["questions"]}
    panel = [reg[j] for j in PANEL]
    OUT.mkdir(parents=True, exist_ok=True); path = OUT / "judgements.jsonl"
    have: Dict[tuple, Dict[str, Any]] = {}
    if path.exists():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    if r.get("score") is not None: have[(r["model"], r["question_id"], r["judge"])] = r
    answers = load_answers(); todo = []
    for a in answers:
        for jid, s in json.loads(a["judge_scores"]).items():          # judgements made during the run
            have.setdefault((a["model"], a["question_id"], jid), {
                "model": a["model"], "provider": a["provider"], "question_id": a["question_id"], "dataset": a["dataset"],
                "judge": jid, "judge_provider": reg[jid]["provider"], "score": float(s), "source": "original run"})
        for j in bi.judges_for(reg[a["model"]], panel):
            if (a["model"], a["question_id"], j["id"]) not in have: todo.append((a, j))
    print(f"{len(answers)} answers; {len(have)} judgements in hand; {len(todo)} to request "
          f"({', '.join(sorted({j['id'] for _, j in todo})) or 'none'})")
    if args.dry_run or not todo:
        _write(path, have); return
    sem = asyncio.Semaphore(args.concurrency)

    async def one(a, j):
        async with sem:
            try:
                reply = await bi._call_llm(bi._judge_prompt(questions[a["question_id"]], a["candidate_answer"]), model_cfg=j, role="judge")
                p = bi._parse_judge_json(reply)
            except Exception as exc:
                print(f"  judge {j['id']} failed on {a['model']}/{a['question_id']}: {type(exc).__name__}: {str(exc)[:120]}", flush=True); return
            if p["score"] is None:
                print(f"  judge {j['id']} gave no score on {a['model']}/{a['question_id']}", flush=True); return
            have[(a["model"], a["question_id"], j["id"])] = {
                "model": a["model"], "provider": a["provider"], "question_id": a["question_id"], "dataset": a["dataset"],
                "judge": j["id"], "judge_provider": j["provider"], "score": float(p["score"]), "source": "added",
                "justification": p["justification"][:600]}

    async def run():
        await asyncio.gather(*[one(a, j) for a, j in todo])
    asyncio.run(run())
    _write(path, have)
    usage = bi.usage_report(panel)
    with open(OUT / "usage.json", "w", encoding="utf-8") as fh: json.dump(usage, fh, indent=1)
    for u in usage: print(f"  {u['model']:22} calls {u['llm_calls']:4d}  ${u['cost_usd']:.2f}  served {u['models_served']}")
    n = collections_count(have)
    print(f"judgements now: {len(have)}; answers with 4 judges: {n[4]}, 3: {n[3]}, 2: {n[2]}; total cost ${sum(u['cost_usd'] for u in usage):.2f}")


def collections_count(have: Dict[tuple, Dict[str, Any]]) -> Dict[int, int]:
    per: Dict[tuple, int] = {}
    for (m, q, _j) in have: per[(m, q)] = per.get((m, q), 0) + 1
    out = {2: 0, 3: 0, 4: 0}
    for v in per.values(): out[v] = out.get(v, 0) + 1
    return out


def _write(path: Path, have: Dict[tuple, Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for k in sorted(have): fh.write(json.dumps(have[k]) + "\n")


if __name__ == "__main__":
    main()
