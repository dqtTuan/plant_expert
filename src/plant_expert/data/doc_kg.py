"""Knowledge Graph extraction (Ollama, resume-safe) and Neo4j AuraDB loader."""
from __future__ import annotations

import json
import re
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np

from plant_expert.advice.model_api import OllamaError, ollama_chat
from plant_expert.data.doc_config import (
    ALLOWED_RELS,
    ALLOWED_TYPES,
    REL_SCHEMA,
    VECTOR_INDEX_NAME,
    DocRAGSettings,
    entity_uid,
    load_doc_settings,
    load_jsonl,
)
from plant_expert.data.neo4j_connection import neo4j_session

NOISE_ENTITY_RE = re.compile(r"^[\d\s.,%/-]+$")

EXTRACT_SYSTEM_PROMPT = """Bạn là hệ thống trích xuất Đồ thị Tri thức (Knowledge Graph) chuyên ngành bảo vệ thực vật.
Chỉ trích xuất thông tin CÓ THẬT trong đoạn văn bản đầu vào (tuyệt đối không tự bịa).
Nếu đoạn văn là mục lục, tài liệu tham khảo, hoặc không chứa kiến thức bệnh cây/thuốc/biện pháp, trả về {"entities": [], "relations": []}.

Schema bắt buộc (JSON):
{
  "entities": [
    {"name": "tên thực thể ngắn gọn, chuẩn tiếng Việt hoặc tên khoa học/hoạt chất", "type": "Crop|Disease|Symptom|Pathogen|Ingredient|Treatment|Warning"}
  ],
  "relations": [
    {"source": "tên thực thể nguồn", "rel": "AFFECTS|HAS_SYMPTOM|CAUSED_BY|TREATED_BY|HAS_MEASURE|HAS_WARNING", "target": "tên thực thể đích", "note": "liều lượng / thời gian cách ly / ghi chú ngắn nếu có"}
  ]
}
Chỉ dùng đúng các type và rel trong schema. Trả về DUY NHẤT 1 đối tượng JSON hợp lệ."""


def _clean_name(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())[:120]


def parse_and_validate(raw_json: str) -> tuple[list[dict], list[dict]]:
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_json, re.DOTALL)
        if not match:
            return [], []
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            return [], []

    entities_out: list[dict] = []
    seen_ent: dict[str, dict] = {}
    for e in data.get("entities") or []:
        if not isinstance(e, dict):
            continue
        name = _clean_name(str(e.get("name", "")))
        etype = str(e.get("type", "")).strip()
        if not name or len(name) < 2 or NOISE_ENTITY_RE.match(name) or etype not in ALLOWED_TYPES:
            continue
        key = name.casefold()
        if key not in seen_ent:
            obj = {"name": name, "type": etype}
            seen_ent[key] = obj
            entities_out.append(obj)

    rels_out: list[dict] = []
    seen_rel: set[tuple[str, str, str]] = set()
    for r in data.get("relations") or []:
        if not isinstance(r, dict):
            continue
        src = _clean_name(str(r.get("source", "")))
        rel = str(r.get("rel", "")).strip().upper()
        tgt = _clean_name(str(r.get("target", "")))
        note = _clean_name(str(r.get("note", "")))
        if not src or not tgt or rel not in ALLOWED_RELS:
            continue
        s_ent = seen_ent.get(src.casefold())
        t_ent = seen_ent.get(tgt.casefold())
        if not s_ent or not t_ent:
            continue

        allowed_src, allowed_tgt = REL_SCHEMA[rel]
        if rel == "AFFECTS" and s_ent["type"] == "Crop" and t_ent["type"] == "Disease":
            s_ent, t_ent = t_ent, s_ent
        elif rel == "HAS_SYMPTOM" and s_ent["type"] == "Crop" and t_ent["type"] == "Disease":
            rel = "AFFECTS"
            s_ent, t_ent = t_ent, s_ent
        elif s_ent["type"] not in allowed_src or t_ent["type"] not in allowed_tgt:
            continue

        rkey = (s_ent["name"].casefold(), rel, t_ent["name"].casefold())
        if rkey not in seen_rel:
            seen_rel.add(rkey)
            rels_out.append({"source": s_ent["name"], "rel": rel, "target": t_ent["name"], "note": note})
    return entities_out, rels_out


def extract_kg(
    settings: DocRAGSettings | None = None,
    *,
    limit: int = 0,
    lang: str = "all",
    crop: str | None = None,
    workers: int = 1,
) -> Path:
    if workers < 1:
        raise ValueError("workers phải lớn hơn hoặc bằng 1")
    cfg = settings or load_doc_settings()
    chunks = load_jsonl(cfg.chunks_path)
    if lang != "all":
        chunks = [c for c in chunks if c.get("lang") == lang]
    if crop:
        chunks = [c for c in chunks if c.get("crop_hint", "").casefold() == crop.casefold()]

    done_ids = {r["chunk_id"] for r in load_jsonl(cfg.triples_path) if "chunk_id" in r}
    todo = [c for c in chunks if c["chunk_id"] not in done_ids]
    if limit > 0:
        todo = todo[:limit]

    print(f"KG Extract ({cfg.ollama_chat_model}): đã xong {len(done_ids):,} | đợt này {len(todo):,} chunks")
    if not todo:
        return cfg.triples_path

    def extract_chunk(chunk: dict) -> dict:
        user_msg = (
            f"Tài liệu: {chunk['doc_id']} (trang {chunk['page']}, cây gợi ý: {chunk['crop_hint']})\n\n"
            f"Đoạn văn:\n{chunk['text']}"
        )
        try:
            raw = ollama_chat(
                [{"role": "system", "content": EXTRACT_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}],
                model=cfg.ollama_chat_model,
                host=cfg.ollama_host,
                temperature=0.0,
                format_json=True,
            )
            entities, relations = parse_and_validate(raw)
            status = "ok"
        except OllamaError as exc:
            print(f"  ⚠️  Lỗi tại {chunk['chunk_id']}: {exc}")
            entities, relations, status = [], [], "error"
        return {
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "page": chunk["page"],
            "crop_hint": chunk["crop_hint"],
            "status": status,
            "entities": entities,
            "relations": relations,
        }

    def results():
        if workers == 1:
            yield from map(extract_chunk, todo)
            return
        remaining = iter(todo)
        with ThreadPoolExecutor(max_workers=min(workers, len(todo))) as pool:
            pending = deque(pool.submit(extract_chunk, chunk) for chunk in islice(remaining, workers))
            for chunk in remaining:
                row = pending.popleft().result()
                pending.append(pool.submit(extract_chunk, chunk))
                yield row
            for future in pending:
                yield future.result()

    total_ent = total_rel = 0
    t0 = time.time()
    with cfg.triples_path.open("a", encoding="utf-8") as fout:
        for idx, row in enumerate(results(), start=1):
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            total_ent += len(row["entities"])
            total_rel += len(row["relations"])
            if idx % 10 == 0 or idx == len(todo):
                rate = idx / max(time.time() - t0, 0.1)
                print(f"  [{idx}/{len(todo)}] +{total_ent} ent, +{total_rel} rel | {rate:.2f} chunk/s")

    print(f"✅ Đã lưu KG triples (resume-safe): {cfg.triples_path}")
    return cfg.triples_path


def push_to_neo4j(settings: DocRAGSettings | None = None, *, clear_lab: bool = False, batch_size: int = 150) -> None:
    cfg = settings or load_doc_settings()
    if not cfg.neo4j_configured:
        raise SystemExit("Bạn chưa điền NEO4J_URI và NEO4J_PASSWORD vào .env!")

    chunks = load_jsonl(cfg.chunks_path)
    npz = np.load(cfg.vectors_path, allow_pickle=True)
    vec_map = {cid: npz["vecs"][i].tolist() for i, cid in enumerate(npz["chunk_ids"].tolist())}
    vector_dim = int(npz["vecs"].shape[1])

    with neo4j_session(cfg.neo4j_uri, cfg.neo4j_username, cfg.neo4j_password, cfg.neo4j_database) as session:
        if clear_lab:
            session.run("MATCH (n:LabChunk) DETACH DELETE n")
            session.run("MATCH (n:LabEntity) DETACH DELETE n")

        session.run("CREATE CONSTRAINT raglab_chunk_id IF NOT EXISTS FOR (c:LabChunk) REQUIRE c.chunk_id IS UNIQUE")
        session.run("CREATE CONSTRAINT raglab_entity_uid IF NOT EXISTS FOR (e:LabEntity) REQUIRE e.uid IS UNIQUE")
        session.run("CREATE INDEX raglab_entity_name IF NOT EXISTS FOR (e:LabEntity) ON (e.name_lower)")
        session.run(
            f"""
            CREATE VECTOR INDEX {VECTOR_INDEX_NAME} IF NOT EXISTS
            FOR (c:LabChunk) ON (c.embedding)
            OPTIONS {{indexConfig: {{`vector.dimensions`: $dim, `vector.similarity_function`: 'cosine'}}}}
            """,
            dim=vector_dim,
        )

        chunk_rows = [{**c, "page": int(c["page"]), "embedding": vec_map[c["chunk_id"]]} for c in chunks if c["chunk_id"] in vec_map]
        for i in range(0, len(chunk_rows), batch_size):
            session.run(
                """
                UNWIND $rows AS row
                MERGE (c:LabChunk {chunk_id: row.chunk_id})
                SET c.doc_id = row.doc_id, c.source_file = row.source_file, c.page = row.page,
                    c.lang = row.lang, c.crop_hint = row.crop_hint, c.text = row.text, c.embedding = row.embedding
                """,
                rows=chunk_rows[i : i + batch_size],
            )

        entities_by_type: dict[str, dict[str, dict]] = defaultdict(dict)
        mentions: list[dict] = []
        rels_by_type: dict[str, list[dict]] = defaultdict(list)

        for rec in load_jsonl(cfg.triples_path):
            cid = rec["chunk_id"]
            local_uid: dict[str, str] = {}
            for e in rec.get("entities", []):
                if e["type"] not in ALLOWED_TYPES:
                    continue
                uid = entity_uid(e["name"], e["type"])
                local_uid[e["name"].casefold()] = uid
                entities_by_type[e["type"]][uid] = {"uid": uid, "name": e["name"], "name_lower": e["name"].casefold(), "type": e["type"]}
                mentions.append({"uid": uid, "chunk_id": cid})
            for r in rec.get("relations", []):
                s_uid, t_uid = local_uid.get(r["source"].casefold()), local_uid.get(r["target"].casefold())
                if r["rel"] in ALLOWED_RELS and s_uid and t_uid:
                    crop = r.get("crop_hint", rec.get("crop_hint")) or ""
                    rels_by_type[r["rel"]].append({
                        "s_uid": s_uid, "t_uid": t_uid, "note": r.get("note", ""), "chunk_id": cid,
                        "crop_key": crop.strip().casefold(),
                    })

        for etype, uid_map in entities_by_type.items():
            rows = list(uid_map.values())
            for i in range(0, len(rows), batch_size):
                session.run(
                    f"UNWIND $rows AS row MERGE (e:LabEntity:{etype} {{uid: row.uid}}) SET e.name = row.name, e.name_lower = row.name_lower, e.type = row.type",
                    rows=rows[i : i + batch_size],
                )
        for i in range(0, len(mentions), batch_size):
            session.run(
                "UNWIND $rows AS row MATCH (e:LabEntity {uid: row.uid}), (c:LabChunk {chunk_id: row.chunk_id}) MERGE (e)-[:MENTIONED_IN]->(c)",
                rows=mentions[i : i + batch_size],
            )
        for rel, rows in rels_by_type.items():
            for i in range(0, len(rows), batch_size):
                session.run(
                    f"""
                    UNWIND $rows AS row
                    MATCH (s:LabEntity {{uid: row.s_uid}}), (t:LabEntity {{uid: row.t_uid}})
                    MERGE (s)-[r:{rel} {{crop_key: row.crop_key}}]->(t)
                    SET r.note = CASE WHEN row.note <> '' THEN row.note ELSE coalesce(r.note, '') END, r.chunk_id = row.chunk_id
                    """,
                    rows=rows[i : i + batch_size],
                )

        c_cnt = session.run("MATCH (n:LabChunk) RETURN count(n) AS n").single()["n"]
        e_cnt = session.run("MATCH (n:LabEntity) RETURN count(n) AS n").single()["n"]
        r_cnt = session.run("MATCH (:LabEntity)-[r]->(:LabEntity) RETURN count(r) AS n").single()["n"]
        print(f"✅ Neo4j AuraDB ready: {c_cnt:,} LabChunk | {e_cnt:,} LabEntity | {r_cnt:,} KG edges")
