import json
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from plant_expert.advice import graphrag, model_api
from plant_expert.data.kg import build_graph
from plant_expert.advice.graphrag import (
    OllamaError, VectorIndex, advise, build_prompt, facts, subgraph,
)

MINI = Path(__file__).parent / "fixtures" / "mini_kg.json"


@pytest.fixture
def kg():
    return json.loads(MINI.read_text(encoding="utf-8"))


def fake_embed(texts: list[str]) -> np.ndarray:
    vecs = []
    for t in texts:
        v = np.zeros(32, dtype=float)
        for ch in t.lower():
            v[ord(ch) % 32] += 1.0
        n = np.linalg.norm(v) or 1.0
        vecs.append(v / n)
    return np.stack(vecs, axis=0)


def test_subgraph_reaches_contraindication(kg):
    G = build_graph(kg)
    sub = subgraph(G, "Late_blight", hops=2)
    assert "contra:c01" in sub.nodes
    assert "ingredient:mancozeb" in sub.nodes


def test_subgraph_excludes_context_nodes(kg):
    G = build_graph(kg)
    sub = subgraph(G, "Late_blight", hops=2)
    assert not any(n.startswith("context:") for n in sub.nodes)
    assert [n for n in sub.nodes if n.startswith("disease:")] == ["disease:Late_blight"]


def test_index_dim_mismatch_raises_ollama_error(tmp_path):
    mdir = tmp_path / "manual"
    mdir.mkdir()
    (mdir / "Late_blight.md").write_text("Đoạn 1\n\nĐoạn 2\n\nĐoạn 3", encoding="utf-8")
    idx = VectorIndex.build(str(mdir), embed=fake_embed)
    with pytest.raises(OllamaError):
        idx.search("mốc sương", k=1, embed=lambda ts: np.ones((len(ts), 64)))



def test_facts_has_warning_and_label_fallback(kg):
    G = build_graph(kg)
    sub = subgraph(G, "Late_blight", hops=2)
    flist = facts(sub, "Late_blight")
    joined = "\n".join(flist)
    assert "CẢNH BÁO:" in joined
    assert "theo hướng dẫn trên nhãn sản phẩm" in joined
    assert "Mancozeb" in joined


def test_prompt_includes_both_retrieval_sources():
    prompt = build_prompt("Treatment?", "Late blight", ["FACT_X"], ["PASS_Y"])
    assert "FACT_X" in prompt and "PASS_Y" in prompt


def test_healthy_skips_llm(kg, tmp_path):
    G = build_graph(kg)
    (tmp_path / "Late_blight.md").write_text("Đoạn 1\n\nĐoạn 2\n\nĐoạn 3", encoding="utf-8")
    idx = VectorIndex.build(tmp_path, embed=fake_embed)
    gen = Mock()
    res = advise("Cây có bệnh gì không?", "healthy", kg, G, idx, generate=gen, embed=fake_embed)
    gen.assert_not_called()
    assert "khỏe" in res["answer"].lower()


def test_ollama_down_raises():
    with pytest.raises(OllamaError):
        graphrag.ollama_embed(["xin chào"], host="http://127.0.0.1:9")


@pytest.mark.parametrize("content", ["Tư vấn từ Qwen", ""])
def test_advise_uses_ollama_by_default(kg, monkeypatch, content):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    response = {"message": {"content": content, "thinking": "Nội dung nội bộ"}}
    urlopen = Mock(return_value=BytesIO(json.dumps(response).encode("utf-8")))
    monkeypatch.setattr(model_api.urllib.request, "urlopen", urlopen)

    result = advise("Cách trị?", "Late_blight", kg, build_graph(kg), None)

    request = urlopen.call_args.args[0]
    assert request.full_url == "http://127.0.0.1:11434/api/chat"
    assert dict(request.header_items()) == {"Content-type": "application/json"}
    payload = json.loads(request.data)
    assert payload["model"] == "qwen3:4b-instruct-2507-q4_K_M"
    assert payload["stream"] is False
    prompt = payload["messages"][0]["content"]
    assert result["facts"] and result["passages"]
    assert all(item in prompt for item in ["Cách trị?", *result["facts"], *result["passages"]])
    if content:
        assert not result["fallback"]
        assert result["answer"] == content
    else:
        assert result["fallback"]
        assert "Cảnh báo chống chỉ định" in result["answer"]


def test_ollama_generation_accepts_local_model_and_host_override(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "localhost:12345")
    monkeypatch.setenv("OLLAMA_MODEL", "plant-qwen-adapter")
    post = Mock(return_value={"message": {"content": "  Xin chào  "}})
    monkeypatch.setattr(model_api, "_post_json", post)
    assert model_api.ollama_generate("Chào") == "Xin chào"
    url, payload = post.call_args.args
    assert url == "http://localhost:12345/api/chat"
    assert payload["model"] == "plant-qwen-adapter"


def test_index_roundtrip(tmp_path):
    mdir = tmp_path / "manual"
    mdir.mkdir()
    (mdir / "Late_blight.md").write_text(
        "Mốc sương do Phytophthora.\n\nDùng Mancozeb hoặc Metalaxyl.\n\nKhông pha kiềm.",
        encoding="utf-8",
    )
    idx = VectorIndex.build(str(mdir), embed=fake_embed)
    idx_path = tmp_path / "index.npz"
    idx.save(str(idx_path))
    idx2 = VectorIndex.load(str(idx_path))
    hits = idx2.search("Mancozeb trị mốc sương", k=2, embed=fake_embed)
    assert len(hits) == 2
    assert all(isinstance(h, str) for h in hits)


def test_advise_offline_fallback(kg, tmp_path):
    mdir = tmp_path / "manual"
    mdir.mkdir()
    (mdir / "Late_blight.md").write_text("Mốc sương do Phytophthora.\n\nDùng Mancozeb.", encoding="utf-8")
    idx = VectorIndex.build(str(mdir), embed=fake_embed)
    idx.chunks.append("OTHER_DISEASE")
    idx.classes.append("Early_blight")
    idx.vecs = np.vstack([idx.vecs, idx.vecs[0]])
    G = build_graph(kg)

    def boom(_prompt: str) -> str:
        raise OllamaError("offline")

    res = advise("Cách trị?", "Late_blight", kg, G, idx, generate=boom, embed=fake_embed)
    assert res["fallback"] is True
    assert set(res["passages"]) == set(idx.chunks[:2])
    assert "Cảnh báo chống chỉ định" in res["answer"]
    assert "Mancozeb" in res["answer"]


def test_advise_queries_neo4j_when_graph_is_none(kg, monkeypatch):
    retrieve = Mock(return_value=subgraph(build_graph(kg), "Late_blight"))
    monkeypatch.setattr("plant_expert.advice.graphrag.disease_subgraph", retrieve)
    result = advise("Cách trị?", "Late_blight", kg, None, None, generate=lambda _: "answer")
    retrieve.assert_called_once_with("Late_blight")
    assert any("Mancozeb" in line for line in result["facts"])
