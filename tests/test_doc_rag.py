"""Unit tests for the unified Document GraphRAG modules in plant_expert."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from plant_expert.advice.doc_rag import LocalGraphStore, LocalVectorStore
from plant_expert.data.doc_config import entity_uid
from plant_expert.data.doc_ingest import (
    clean_text,
    infer_crop_hint,
    infer_lang,
    semantic_chunk_sentences,
    split_into_chunks,
    split_sentences,
)
from plant_expert.data.doc_kg import parse_and_validate
from plant_expert.data.doc_kg_rules import build_rules, extract_chunk


def test_infer_crop_hint_and_lang():
    assert infer_crop_hint("VN_cam_nang_chan_doan_benh_cay_ACIAR.pdf") == "Chung"
    assert infer_crop_hint("VN_cam_greening_quy_trinh_Cuc_BVTV.pdf") == "Cam"
    assert infer_crop_hint("EN_ca_chua_cam_nang_IPM_UC.pdf") == "Cà chua"
    assert infer_lang("VN_bi_do_phan_trang_VAAS.pdf", "hello") == "vi"
    assert infer_lang("EN_nho_cam_nang_IPM_UC.pdf", "xin chào") == "en"
    assert infer_lang("EN_nho_cam_nang_IPM_UC_vi.pdf", "hello") == "vi"
    assert infer_crop_hint("EN_ot_chuong_cam_nang_IPM_UC_vi.pdf") == "Ớt chuông"
    assert infer_crop_hint("potato_tomato_late_blight_purdue_bp80w_vi.pdf", "khoai_tay") == "Khoai tây"
    assert infer_crop_hint("squash_powdery_mildew_vegetables_uc_ipm_vi.pdf", "bi") == "Bí đỏ"
    assert infer_crop_hint("tomato_leaf_mold_uiuc_vi.pdf", "PDF") == "Cà chua"


def test_clean_text_merges_soft_wraps_and_strips_banner():
    raw = (
        "Bản dịch tiếng Việt — Tài liệu gốc: x.pdf\n"
        "Dịch tễ học\n"
        "Bệnh đốm mắt cua phát triển mạnh ở\n"
        "mức nhiệt độ cao. Độ ẩm lá là yếu tố\n"
        "quan trọng nhất.\n"
        "Hình 5. Vết bệnh trên lá"
    )
    cleaned = clean_text(raw)
    assert "Tài liệu gốc" not in cleaned
    lines = cleaned.split("\n")
    assert lines[0] == "Dịch tễ học"
    assert lines[1] == "Bệnh đốm mắt cua phát triển mạnh ở mức nhiệt độ cao. Độ ẩm lá là yếu tố quan trọng nhất."
    assert lines[2].startswith("Hình 5.")


def test_clean_text_and_chunking():
    raw = "Late blight is a serious dis-\nease of tomato.\r\n\r\n\r\nUse resistant varieties."
    cleaned = clean_text(raw)
    assert "disease of tomato." in cleaned
    assert "\r" not in cleaned
    long_text = ("Bệnh mốc sương gây hại nặng trên lá cà chua trong mùa mưa ẩm. " * 20).strip()
    chunks = split_into_chunks(long_text, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 3
    assert all(40 <= len(c) <= 200 for c in chunks)


def test_semantic_chunking_splits_at_topic_shift():
    sents = [
        "Bệnh mốc sương trên cà chua gây đốm nâu ướt trên lá vào mùa mưa ẩm kéo dài.",
        "Lá bị bệnh thường có lớp mốc trắng mịn ở mặt dưới khi độ ẩm không khí cao.",
        "Biện pháp canh tác gồm chọn giống kháng bệnh và luân canh với cây khác họ cà.",
        "Phun luân phiên các hoạt chất gốc đồng hoặc Mancozeb theo hướng dẫn trên nhãn.",
    ]
    # First 2 sentences share topic A ([1,0]), next 2 share topic B ([0,1])
    vecs = np.array([[1.0, 0.0], [0.98, 0.2], [0.0, 1.0], [0.1, 0.99]], dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    chunks = semantic_chunk_sentences(sents, vecs, max_chunk_size=800, min_chunk_size=80, sim_threshold=0.55)
    assert len(chunks) == 2
    assert "mốc trắng" in chunks[0] and "Mancozeb" not in chunks[0]
    assert "Mancozeb" in chunks[1] and "mốc trắng" not in chunks[1]
    assert len(split_sentences("Câu một rất rõ ràng. Câu hai cũng rất rõ ràng.")) == 2


def test_kg_parse_validates_schema_and_flips_reversed_affects():
    raw = json.dumps(
        {
            "entities": [
                {"name": "Bí đỏ", "type": "Crop"},
                {"name": "Bệnh phấn trắng", "type": "Disease"},
                {"name": "30%", "type": "Treatment"},
                {"name": "Mancozeb", "type": "Ingredient"},
            ],
            "relations": [
                {"source": "Bí đỏ", "rel": "HAS_SYMPTOM", "target": "Bệnh phấn trắng", "note": "nhiễm nặng"},
                {"source": "Bệnh phấn trắng", "rel": "TREATED_BY", "target": "Mancozeb", "note": "theo nhãn"},
            ],
        },
        ensure_ascii=False,
    )
    entities, rels = parse_and_validate(raw)
    names = {e["name"] for e in entities}
    assert "30%" not in names
    assert {"Bí đỏ", "Bệnh phấn trắng", "Mancozeb"} == names
    assert ("Bệnh phấn trắng", "AFFECTS", "Bí đỏ") in {(r["source"], r["rel"], r["target"]) for r in rels}
    assert ("Bệnh phấn trắng", "TREATED_BY", "Mancozeb") in {(r["source"], r["rel"], r["target"]) for r in rels}


def test_entity_uid_deduplicates_disease_prefix():
    assert entity_uid("Bệnh phấn trắng", "Disease") == entity_uid("phấn trắng", "Disease")


def test_local_vector_and_graph_stores(tmp_path: Path, monkeypatch):
    chunks = [
        {"chunk_id": "c1", "doc_id": "doc1", "page": 1, "lang": "vi", "crop_hint": "Cà chua", "text": "Bệnh mốc sương"},
        {"chunk_id": "c2", "doc_id": "doc2", "page": 2, "lang": "vi", "crop_hint": "Cam", "text": "Bệnh greening"},
    ]
    vecs = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    monkeypatch.setattr(
        "plant_expert.advice.doc_rag.ollama_embed",
        lambda texts, model=None, host=None: np.array([[0.9, 0.1]], dtype=np.float32),
    )
    store = LocalVectorStore(chunks, vecs)
    hits = store.search("mốc sương", top_k=1)
    assert hits[0][1]["chunk_id"] == "c1"

    triples = tmp_path / "kg_triples.jsonl"
    triples.write_text(
        json.dumps(
            {
                "chunk_id": "c1",
                "entities": [{"name": "Mốc sương", "type": "Disease"}, {"name": "Cà chua", "type": "Crop"}],
                "relations": [{"source": "Mốc sương", "rel": "AFFECTS", "target": "Cà chua", "note": ""}],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    gstore = LocalGraphStore(triples)
    facts = gstore.get_facts(["c1"], "mốc sương")
    assert any("Mốc sương" in f and "Cà chua" in f for f in facts)


def test_local_graph_uses_the_crops_scope_for_shared_disease_names(tmp_path):
    path = tmp_path / "kg_triples.jsonl"
    records = [
        {
            "chunk_id": "c1",
            "crop_hint": "Nho",
            "entities": [{"name": "Bệnh phấn trắng", "type": "Disease"}],
            "relations": [
                {"source": "Bệnh phấn trắng", "rel": "HAS_SYMPTOM", "target": "Đốm vàng úa"},
                {"source": "Bệnh phấn trắng", "rel": "HAS_SYMPTOM", "target": "Lá biến dạng", "crop_hint": "Anh đào"},
            ],
        },
    ]
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in records), encoding="utf-8")
    graph = LocalGraphStore(path)
    facts = graph.get_facts(["c1"], "Bệnh phấn trắng", crop_hint="Anh đào")
    assert len(facts) == 1 and "Lá biến dạng" in facts[0]


def test_rule_extraction_rejects_question_and_requires_reviewed_evidence():
    names, rules = build_rules()
    chunk = {
        "chunk_id": "tomato_bacterial_spot_uw_madison::p001_c02",
        "doc_id": "tomato_bacterial_spot_uw_madison",
        "page": 1,
        "crop_hint": "Cà chua",
        "text": "Triệu chứng của bệnh đốm vi khuẩn như thế nào?",
    }
    scope = "Bệnh đốm vi khuẩn", "title"
    assert extract_chunk(chunk, names, rules, scope)["relations"] == []
    chunk["text"] += " Trên lá, bệnh xuất hiện dưới dạng các vết tròn nhỏ (đường kính nhỏ hơn ⅛ inch), đôi khi có dạng úng nước."
    relations = extract_chunk(chunk, names, rules, scope)["relations"]
    assert len(relations) == 1
    assert relations[0]["reviewed"] and relations[0]["crop_hint"] == "Cà chua"
    assert relations[0]["evidence"] in chunk["text"]
