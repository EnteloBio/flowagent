"""A run whose steps all succeeded is checked against the request before it is called a success."""
import asyncio
import json

import pytest

from flowagent.core import fulfilment as ful
from flowagent.core.workflow_manager import WorkflowManager


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.seen = reply, None

    async def _call_openai(self, messages, **_):
        self.seen = messages
        if isinstance(self.reply, Exception):
            raise self.reply
        return json.dumps(self.reply)

    @staticmethod
    def _clean_llm_response(text):
        return text


def _run(tmp_path, table_lines=40, groups=None):
    (tmp_path / "work").mkdir(); (tmp_path / "results").mkdir()
    (tmp_path / "work" / "groups.json").write_text(json.dumps(groups or {"treated": ["s1", "s2"], "control": ["s3"]}))
    (tmp_path / "results" / "table.tsv").write_text("".join(f"row{i}\t1\n" for i in range(table_lines)))
    steps = [{"name": "group_samples", "command": "python make_groups.py > work/groups.json", "outputs": ["work/groups.json"]},
             {"name": "compare", "command": "compare --groups work/groups.json --out results/table.tsv", "outputs": ["results/table.tsv"]}]
    results = [{"step_name": "group_samples", "status": "completed", "stdout": "", "stderr": ""},
               {"step_name": "compare", "status": "completed", "stdout": "done", "stderr": "", "fixed_command": None}]
    return steps, results


def test_evidence_includes_commands_outputs_and_files_named_in_commands(tmp_path):
    steps, results = _run(tmp_path, groups={"treated": ["s1", "s2"], "control": []})
    ev = ful.gather_evidence(steps, results, tmp_path)
    assert [s["name"] for s in ev["steps"]] == ["group_samples", "compare"]
    assert ev["steps"][1]["declared_outputs"]["results/table.tsv"].endswith("40 data line(s)")
    assert '"control": []' in ev["small_files_named_in_commands"]["work/groups.json"]
    assert ful.missing_outputs(ev) == []


def test_missing_or_empty_declared_output_is_unmet_without_asking_a_model(tmp_path):
    steps, results = _run(tmp_path)
    (tmp_path / "results" / "table.tsv").write_text("")
    rec = asyncio.run(ful.check_fulfilment(FakeLLM({"requirements": [], "summary": ""}), "compare treated with control", steps, results, tmp_path))
    assert rec["verdict"] == "unmet" and "EMPTY" in rec["missing_outputs"][0]


@pytest.mark.parametrize("reqs, verdict", [
    ([{"requirement": "compare against the control group", "status": "met", "impact": None, "evidence": "control: s3"}], "met"),
    ([{"requirement": "use tool A", "status": "not_met", "impact": "deviation", "evidence": "tool B was run"}], "deviations"),
    ([{"requirement": "compare against the control group", "status": "not_met", "impact": "invalidates_result", "evidence": "control list is empty"}], "unmet"),
    ([{"requirement": "threshold 0.05", "status": "unclear", "impact": "invalidates_result", "evidence": "not shown"}], "met"),
    ([{"requirement": "x", "status": "not_met", "impact": "nonsense", "evidence": "y"}], "deviations"),
])
def test_verdict_follows_the_most_serious_unmet_requirement(tmp_path, reqs, verdict):
    steps, results = _run(tmp_path)
    llm = FakeLLM({"requirements": reqs, "summary": "s"})
    rec = asyncio.run(ful.check_fulfilment(llm, "compare treated with control using tool A at 0.05", steps, results, tmp_path))
    assert rec["verdict"] == verdict
    assert "compare treated with control" in llm.seen[1]["content"] and "work/groups.json" in llm.seen[1]["content"]


def test_a_failed_check_reports_unverified_not_success_or_failure(tmp_path):
    steps, results = _run(tmp_path)
    rec = asyncio.run(ful.check_fulfilment(FakeLLM(RuntimeError("no service")), "request", steps, results, tmp_path))
    assert rec["verdict"] == "unverified" and "could not be completed" in rec["summary"]


def test_an_unmet_request_is_not_reported_as_success():
    result = {"status": "success"}
    rec = {"verdict": "unmet", "missing_outputs": [], "summary": "",
           "requirements": [{"requirement": "compare against the control group", "status": "not_met", "impact": "invalidates_result", "evidence": "control list is empty"}]}
    WorkflowManager._apply_fulfilment(result, rec)
    assert result["status"] == "unfulfilled" and "did NOT do what was asked" in result["error"] and "control list is empty" in result["error"]
    for verdict in ("met", "deviations", "unverified"):
        ok = {"status": "success"}
        WorkflowManager._apply_fulfilment(ok, {"verdict": verdict, "requirements": [], "missing_outputs": [], "summary": ""})
        assert ok["status"] == "success" and ok["fulfilment"]["verdict"] == verdict


def test_check_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("FLOWAGENT_FULFILMENT_CHECK", "false")
    assert not ful.is_enabled()
    monkeypatch.delenv("FLOWAGENT_FULFILMENT_CHECK")
    assert ful.is_enabled()
