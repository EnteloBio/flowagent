"""An edge-free plan runs in listed order only when the dependency schema is off."""
import asyncio

import pytest

from flowagent.core.workflow_dag import WorkflowDAG

STEPS = ["download", "index", "quant", "deseq2", "multiqc"]


def _dag(deps=None):
    dag = WorkflowDAG(executor_type="local")
    for i, name in enumerate(STEPS):
        dag.add_step({"name": name, "command": f"echo {name}"}, (deps or {}).get(name))
    return dag


def test_schema_off_edgeless_plan_is_sequential(monkeypatch):
    monkeypatch.setenv("LLM_DAG_AWARE", "false")
    assert _dag()._get_execution_batches() == [[s] for s in STEPS]


def test_schema_on_edgeless_plan_is_one_parallel_batch(monkeypatch):
    monkeypatch.setenv("LLM_DAG_AWARE", "true")
    batches = _dag()._get_execution_batches()
    assert len(batches) == 1 and sorted(batches[0]) == sorted(STEPS)


def test_schema_off_plan_with_edges_still_uses_dependencies(monkeypatch):
    monkeypatch.setenv("LLM_DAG_AWARE", "false")
    deps = {"index": ["download"], "quant": ["index"], "deseq2": ["quant"], "multiqc": ["quant"]}
    batches = _dag(deps)._get_execution_batches()
    assert batches[:3] == [["download"], ["index"], ["quant"]] and sorted(batches[3]) == ["deseq2", "multiqc"]


def test_schema_off_steps_execute_in_listed_order(monkeypatch):
    monkeypatch.setenv("LLM_DAG_AWARE", "false")
    seen = []

    async def run(step):
        seen.append(step["name"])
        return {"status": "completed", "job_id": step["name"]}

    asyncio.run(_dag().execute_parallel(execute_fn=run))
    assert seen == STEPS
