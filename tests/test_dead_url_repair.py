"""Missing download URLs in a plan are found and repaired before execution."""
import asyncio
import json

import pytest

from flowagent.core import live_catalog
from flowagent.core.llm import LLMInterface
from flowagent.core.reference_registry import PREBUILT_BOWTIE2_INDEXES

BAD = "https://indexes.example.org/bowtie2/human_index_v1.tar.gz"   # a made-up address; its status is mocked
GOOD = PREBUILT_BOWTIE2_INDEXES["GRCh38"]


def _plan(url=BAD):
    return [
        {"name": "create_directories", "command": "mkdir -p raw_data/index results", "dependencies": []},
        {"name": "download_index", "command": f"curl -fSL -o raw_data/index/idx.tar.gz {url} && tar -xzf raw_data/index/idx.tar.gz -C raw_data/index",
         "dependencies": ["create_directories"], "outputs": ["raw_data/index"]},
        {"name": "align", "command": "bowtie2 -x raw_data/index/human_index_v1 -U reads.fq.gz -S out.sam", "dependencies": ["download_index"]},
        {"name": "fetch_list", "command": "curl -s 'https://www.encodeproject.org/experiments/${ACC}/?format=json' > meta.json", "dependencies": []},
    ]


@pytest.fixture
def llm(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x"); monkeypatch.setenv("LLM_PROVIDER", "openai")
    obj = LLMInterface()
    status = {BAD: 404, GOOD: 200}
    async def fake_status(url, **_):
        return status.get(url)
    monkeypatch.setattr(live_catalog, "url_status", fake_status)
    obj._calls = []
    return obj


def test_static_urls_skip_templated_ones():
    urls = [u for s in _plan() for u in LLMInterface._static_urls(s["command"])]
    assert urls == [BAD]


def test_dead_url_is_repaired_and_downstream_step_updated(llm, monkeypatch):
    async def fake_llm(messages, **_):
        llm._calls.append(messages)
        return json.dumps({"steps": [
            {"name": "download_index", "command": f"curl -fSL -o raw_data/index/idx.zip {GOOD} && unzip -o raw_data/index/idx.zip -d raw_data/index"},
            {"name": "align", "command": "bowtie2 -x raw_data/index/GRCh38_noalt_as -U reads.fq.gz -S out.sam"},
            {"name": "not_in_plan", "command": "rm -rf /"}]})
    monkeypatch.setattr(llm, "_call_openai", fake_llm)
    steps = asyncio.run(llm.repair_dead_urls(_plan()))
    assert len(llm._calls) == 1 and BAD in llm._calls[0][1]["content"] and GOOD in llm._calls[0][1]["content"]
    assert [s["name"] for s in steps] == ["create_directories", "download_index", "align", "fetch_list"]   # nothing added or removed
    assert GOOD in steps[1]["command"] and BAD not in steps[1]["command"]
    assert "GRCh38_noalt_as" in steps[2]["command"] and steps[2]["dependencies"] == ["download_index"]
    assert "dead_urls" not in steps[0]


def test_live_plan_makes_no_model_call(llm, monkeypatch):
    async def boom(*a, **k):
        raise AssertionError("model must not be called when every URL exists")
    monkeypatch.setattr(llm, "_call_openai", boom)
    steps = asyncio.run(llm.repair_dead_urls(_plan(GOOD)))
    assert GOOD in steps[1]["command"]


def test_unrepaired_url_is_reported(llm, monkeypatch):
    async def useless(messages, **_):
        return json.dumps({"steps": [{"name": "download_index", "command": f"curl -fSL -O {BAD}"}]})
    monkeypatch.setattr(llm, "_call_openai", useless)
    steps = asyncio.run(llm.repair_dead_urls(_plan()))
    assert steps[0]["dead_urls"] == [BAD]


def test_unreachable_server_is_not_treated_as_missing(llm, monkeypatch):
    async def unknown(url, **_):
        return None
    monkeypatch.setattr(live_catalog, "url_status", unknown)
    async def boom(*a, **k):
        raise AssertionError("no repair when the status is unknown")
    monkeypatch.setattr(llm, "_call_openai", boom)
    asyncio.run(llm.repair_dead_urls(_plan()))


def test_refused_download_counts_as_unavailable_and_fallback_chain_is_replaced(llm, monkeypatch):
    from flowagent.core.reference_registry import VERIFIED_REFERENCE_URLS
    a = "https://mirror-one.example.org/references/human_genome.fa.gz"   # made-up addresses; statuses are mocked
    b = "https://mirror-two.example.org/references/human_genome.fa.gz"
    good = next(v for k, v in VERIFIED_REFERENCE_URLS.items() if "analysis set" in k)
    status = {a: 404, b: 403, good: 200}
    async def fake_status(url, **_):
        return status.get(url)
    monkeypatch.setattr(live_catalog, "url_status", fake_status)
    plan = [{"name": "download_reference_genome", "command": f"curl -fSL -o ref.fa.gz {a} || curl -fSL -o ref.fa.gz {b}; gunzip -f ref.fa.gz", "dependencies": []}]
    seen = {}
    async def fake_llm(messages, **_):
        seen["user"] = messages[1]["content"]
        return json.dumps({"steps": [{"name": "download_reference_genome", "command": f"curl -fSL -o ref.fa.gz {good}; gunzip -f ref.fa.gz"}]})
    monkeypatch.setattr(llm, "_call_openai", fake_llm)
    steps = asyncio.run(llm.repair_dead_urls(plan))
    assert a in seen["user"] and b in seen["user"] and good in seen["user"]
    assert good in steps[0]["command"] and a not in steps[0]["command"] and b not in steps[0]["command"]
    assert "dead_urls" not in steps[0]


def test_verified_addresses_are_well_formed():
    from flowagent.core.reference_registry import VERIFIED_REFERENCE_URLS
    urls = list(VERIFIED_REFERENCE_URLS.values()) + list(PREBUILT_BOWTIE2_INDEXES.values())
    assert len(urls) == len(set(urls)) == 16 and all(u.startswith("https://") and " " not in u for u in urls)
