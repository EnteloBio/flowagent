"""A plan records which steps a model wrote and which fixed code wrote."""
import asyncio
import json

from flowagent.core.llm import LLMInterface


def _llm():
    llm = LLMInterface.__new__(LLMInterface)
    import logging
    llm.logger = logging.getLogger("test")
    return llm


def test_untagged_steps_are_builder_steps():
    llm = _llm()
    prov = llm.step_provenance([{"name": "download", "command": "x"}, {"name": "quant", "command": "y"}])
    assert prov["n_steps"] == 2 and prov["n_model"] == 0 and prov["n_builder"] == 2
    assert {r["written_by"] for r in prov["steps"]} == {"builder"}


def test_model_and_revised_steps_are_reported():
    llm = _llm()
    steps = [{"name": "download", "command": "x"}, {"name": "align", "command": "y"}, {"name": "call", "command": "z"}]
    llm._note_model_steps(steps[1:])
    llm._note_model_steps(steps[:1], revised=True)
    prov = llm.step_provenance(steps)
    by = {r["name"]: r for r in prov["steps"]}
    assert by["download"] == {"name": "download", "written_by": "builder", "model_contribution": "none", "revised_by_model": True}
    assert by["align"]["written_by"] == "model" and by["call"]["written_by"] == "model"
    assert (prov["n_model"], prov["n_builder"], prov["n_revised_by_model"]) == (2, 1, 1)


def test_record_is_kept_off_the_steps():
    """Nothing is added to a step, so what a model is shown during planning is unchanged."""
    llm = _llm()
    steps = [{"name": "a", "command": "x"}]
    before = json.dumps(steps, sort_keys=True)
    llm._note_model_steps(steps)
    llm.step_provenance(steps)
    assert json.dumps(steps, sort_keys=True) == before


def test_plan_carries_provenance_and_is_reset_between_plans():
    llm = _llm()
    calls = []

    async def fake_plan(prompt, *, context=None):
        calls.append(prompt)
        steps = [{"name": "fixed_download", "command": "x"}, {"name": f"model_step_{len(calls)}", "command": "y"}]
        llm._note_model_steps(steps[1:])
        return {"workflow_type": "t", "steps": steps}

    llm._plan_workflow = fake_plan
    first = asyncio.run(llm.generate_workflow_plan("one"))
    second = asyncio.run(llm.generate_workflow_plan("two"))
    assert first["_provenance"]["n_model"] == 1 and first["_provenance"]["n_builder"] == 1
    assert [r["name"] for r in second["_provenance"]["steps"] if r["written_by"] == "model"] == ["model_step_2"]


def test_builder_steps_that_depend_on_a_model_are_distinguished():
    llm = _llm()
    llm._model_values = {"sheet"}
    steps = [{"name": "sheet", "command": "build --labels 'a,b'"},
             {"name": "write_script", "command": f"python -m {LLMInterface._RUNTIME_MODEL_HELPERS[0]} --out s.R"},
             {"name": "run_script", "command": "Rscript s.R"}]
    prov = llm.step_provenance(steps)
    assert [r["model_contribution"] for r in prov["steps"]] == ["values", "script at run time", "none"]
    assert prov["n_model"] == 0 and prov["n_builder_with_model_content"] == 2
