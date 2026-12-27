"""Document GraphRAG pipeline: local/Neo4j vector store, KG traversal, and Ollama synthesis."""
from __future__ import annotations

import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from plant_expert.advice.model_api import OllamaError, ollama_chat, ollama_embed
from plant_expert.advice.retrieval import facts as kg_facts, subgraph as kg_subgraph
from plant_expert.data.doc_config import (
    REL_VI,
    SUPPORTED_EXTS,
    VECTOR_INDEX_NAME,
    DocRAGSettings,
    load_doc_settings,
    load_jsonl,
)
from plant_expert.data.kg import build_graph, load_kg
from plant_expert.data.neo4j_connection import neo4j_session

TOMATO_CONDITION_TO_KG_ID = {
    "đốm vi khuẩn": "Bacterial_spot",
    "đốm vòng sớm": "Early_blight",
    "mốc sương": "Late_blight",
    "mốc lá": "Leaf_Mold",
    "đốm lá septoria": "Septoria_leaf_spot",
    "nhện đỏ hai chấm": "Spider_mites",
    "đốm vòng target spot": "Target_Spot",
    "xoăn vàng lá": "Yellow_Leaf_Curl_Virus",
    "khảm lá": "Mosaic_virus",
    "lá khỏe": "healthy",
}


def load_tomato_kg_facts(crop: str | None, condition: str | None, question: str = "") -> list[str]:
    """Pull curated Vietnamese treatment & contraindication facts from kg/kg.json when relevant."""
    kg_path = load_doc_settings().data_dir.parent.parent / "kg" / "kg.json"
    if not kg_path.exists():
        return []

    target_id = None
    if condition:
        target_id = TOMATO_CONDITION_TO_KG_ID.get(condition.strip().casefold())
    if target_id is None and (crop is None or crop.strip().casefold() == "cà chua"):
        q_low = question.casefold()
        for vi_name, did in TOMATO_CONDITION_TO_KG_ID.items():
            if did != "healthy" and vi_name in q_low:
                target_id = did
                break
    if not target_id or target_id == "healthy":
        return []
    try:
        kg = load_kg(str(kg_path), strict_counts=False)
        graph = build_graph(kg)
        sub = kg_subgraph(graph, target_id, hops=2)
        return kg_facts(sub, target_id)
    except Exception:
        return []

QA_SYSTEM_PROMPT = (
    "Bạn là trợ lý nông nghiệp tư vấn bệnh cây trồng cho nông dân bằng tiếng Việt.\n"
    "Trả lời ngắn gọn, tự nhiên, dễ hiểu như đang trò chuyện trực tiếp.\n"
    "QUY TẮC:\n"
    "1. Chỉ dựa trên NGỮ CẢNH TÀI LIỆU và TRI THỨC ĐỒ THỊ bên dưới; nếu tài liệu tiếng Anh hãy dịch tự nhiên sang tiếng Việt.\n"
    "2. Không tự bịa tên thuốc, liều lượng hay thời gian cách ly nếu tài liệu không nêu.\n"
    "3. Nếu ngữ cảnh chưa đủ thông tin cho câu hỏi, nói thẳng phần còn thiếu.\n"
    "4. Trích dẫn bằng mã [E01], [E02] ngay sau ý tương ứng. Ứng dụng sẽ tự liệt kê nguồn.\n"
    "5. Dùng tên bệnh tiếng Việt trong kết quả nhận diện. Diễn giải triệu chứng bằng tiếng Việt, "
    "không chép nguyên câu tiếng Anh. Chỉ giữ nguyên tên khoa học và tên hoạt chất."
)


def _has_english_prose(answer: str) -> bool:
    # Look for English sentences while allowing scientific names and short terms.
    for phrase in re.findall(r"[A-Za-z]+(?:[\s,()'-]+[A-Za-z]+){5,}", answer.lower()):
        if re.search(r"\b(the|and|of|is|are|can|with|from|on|to|in|for)\b", phrase):
            return True
    return False


class LocalVectorStore:
    def __init__(self, chunks: list[dict], vecs: np.ndarray):
        self.chunks = chunks
        self.vecs = vecs.astype(np.float32)

    @classmethod
    def load(cls, settings: DocRAGSettings | None = None) -> "LocalVectorStore":
        cfg = settings or load_doc_settings()
        chunks = load_jsonl(cfg.chunks_path)
        npz = np.load(cfg.vectors_path, allow_pickle=True)
        chunk_ids = npz["chunk_ids"].tolist()
        by_id = {c["chunk_id"]: c for c in chunks}
        aligned = [by_id[cid] for cid in chunk_ids if cid in by_id]
        return cls(aligned, npz["vecs"][: len(aligned)])

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        crop_hint: str | None = None,
        settings: DocRAGSettings | None = None,
    ) -> list[tuple[float, dict]]:
        cfg = settings or load_doc_settings()
        qv = ollama_embed([query], model=cfg.ollama_embed_model, host=cfg.ollama_host)[0].astype(np.float32)
        scores = self.vecs @ qv
        indices = (
            [i for i, c in enumerate(self.chunks) if c.get("crop_hint") in (crop_hint, "Chung")]
            if crop_hint
            else list(range(len(self.chunks)))
        )
        if not indices:
            return []
        sub_scores = scores[indices]
        order = np.argsort(-sub_scores)[:top_k]
        return [(float(sub_scores[j]), self.chunks[indices[j]]) for j in order]


def build_doc_vectors(
    settings: DocRAGSettings | None = None,
    batch_size: int = 32,
    checkpoint_every: int = 15,
    *,
    fresh: bool = False,
) -> Path:
    cfg = settings or load_doc_settings()
    chunks = load_jsonl(cfg.chunks_path)
    total = len(chunks)

    done_ids: list[str] = []
    done_vecs: list[np.ndarray] = []
    if cfg.vectors_path.exists() and not fresh:
        prev = np.load(cfg.vectors_path, allow_pickle=True)
        # Chỉ giữ lại vector của những chunk còn tồn tại trong chunks.jsonl hiện tại
        current_ids = {c["chunk_id"] for c in chunks}
        prev_ids = prev["chunk_ids"].tolist()
        keep = [i for i, cid in enumerate(prev_ids) if cid in current_ids]
        done_ids = [prev_ids[i] for i in keep]
        if keep:
            done_vecs = [prev["vecs"][keep].astype(np.float32)]
        dropped = len(prev_ids) - len(keep)
        if dropped:
            print(f"  Bỏ {dropped:,} vector cũ không còn khớp chunk nào.")

    done_set = set(done_ids)
    todo = [c for c in chunks if c["chunk_id"] not in done_set]
    print(f"Embedding ({cfg.ollama_embed_model}): {len(done_ids):,}/{total:,} sẵn có | cần chạy {len(todo):,}")
    t0 = time.time()

    for b_idx, start in enumerate(range(0, len(todo), batch_size), start=1):
        batch = todo[start : start + batch_size]
        texts = [f"[{c['crop_hint']}] {c['text']}" for c in batch]
        done_ids.extend(c["chunk_id"] for c in batch)
        done_vecs.append(ollama_embed(texts, model=cfg.ollama_embed_model, host=cfg.ollama_host).astype(np.float32))

        if b_idx % checkpoint_every == 0 or start + batch_size >= len(todo):
            merged = np.vstack(done_vecs)
            np.savez_compressed(cfg.vectors_path, chunk_ids=np.array(done_ids, dtype=object), vecs=merged)
            done_vecs = [merged]
            rate = (len(done_ids) - len(done_set)) / max(time.time() - t0, 0.1)
            print(f"  {len(done_ids):,}/{total:,} ({len(done_ids)/total:.1%}) | {rate:.1f} chunks/s")

    print(f"✅ Đã lưu vector index tại: {cfg.vectors_path}")
    return cfg.vectors_path


class LocalGraphStore:
    def __init__(self, triples_path: Path):
        self.chunk_entities: dict[str, set[str]] = defaultdict(set)
        self.edges: dict[str, list[tuple[str, str, str, str, str]]] = defaultdict(list)
        for rec in load_jsonl(triples_path):
            cid = rec["chunk_id"]
            for e in rec.get("entities", []):
                self.chunk_entities[cid].add(e["name"].casefold())
            for r in rec.get("relations", []):
                crop = r.get("crop_hint", rec.get("crop_hint")) or ""
                edge = (r["source"], r["rel"], r["target"], r.get("note", ""), crop)
                self.edges[r["source"].casefold()].append(edge)
                self.edges[r["target"].casefold()].append(edge)

    def get_facts(self, chunk_ids: list[str], query: str, max_facts: int = 12, *, crop_hint: str | None = None) -> list[str]:
        seeds: set[str] = set()
        for cid in chunk_ids:
            seeds.update(self.chunk_entities.get(cid, set()))
        q_low = query.casefold()
        for ent_key in self.edges:
            if len(ent_key) >= 4 and ent_key in q_low:
                seeds.add(ent_key)

        facts: list[str] = []
        seen: set[tuple[str, str, str]] = set()
        crop_key = (crop_hint or "").strip().casefold()
        for s in sorted(seeds):
            for src, rel, tgt, note, crop in self.edges.get(s, []):
                if crop_key and crop.strip().casefold() != crop_key:
                    continue
                key = (src.casefold(), rel, tgt.casefold())
                if key in seen:
                    continue
                seen.add(key)
                facts.append(f"{src} — {REL_VI.get(rel, rel)} — {tgt}" + (f" ({note})" if note else ""))
                if len(facts) >= max_facts:
                    return facts
        return facts


class DocGraphRAGPipeline:
    def __init__(self, settings: DocRAGSettings | None = None, force_local: bool = False):
        self.settings = settings or load_doc_settings()
        self.use_neo4j = (not force_local) and self.settings.neo4j_configured
        self.backend = "neo4j" if self.use_neo4j else "local"
        self._local_vec: LocalVectorStore | None = None
        self._local_graph: LocalGraphStore | None = None

    def _ensure_local(self) -> None:
        if self._local_vec is None:
            self._local_vec = LocalVectorStore.load(self.settings)
        if self._local_graph is None:
            self._local_graph = LocalGraphStore(self.settings.triples_path)

    def _retrieve_neo4j(self, query: str, top_k: int, mode: str, crop_hint: str | None = None) -> tuple[list[tuple[float, dict]], list[str]]:
        qv = ollama_embed([query], model=self.settings.ollama_embed_model, host=self.settings.ollama_host)[0].tolist()
        chunks: list[tuple[float, dict]] = []
        facts: list[str] = []
        with neo4j_session(
            self.settings.neo4j_uri, self.settings.neo4j_username, self.settings.neo4j_password, self.settings.neo4j_database
        ) as session:
            res = session.run(
                f"""
                CALL db.index.vector.queryNodes('{VECTOR_INDEX_NAME}', $k, $qv)
                YIELD node AS c, score
                RETURN c.chunk_id AS chunk_id, c.doc_id AS doc_id, c.source_file AS source_file,
                       c.page AS page, c.lang AS lang, c.crop_hint AS crop_hint, c.text AS text, score
                """,
                k=top_k,
                qv=qv,
            )
            for row in res:
                chunks.append((float(row["score"]), dict(row)))
            if mode == "hybrid" and chunks:
                gres = session.run(
                    """
                    MATCH (c:LabChunk)<-[:MENTIONED_IN]-(e:LabEntity)
                    WHERE c.chunk_id IN $cids
                    MATCH (e)-[r]->(nb:LabEntity)
                    OPTIONAL MATCH (origin:LabChunk {chunk_id: r.chunk_id})
                    WITH e, r, nb, origin
                    WHERE $crop = '' OR coalesce(r.crop_key, toLower(trim(origin.crop_hint)), '') = $crop
                    RETURN DISTINCT e.name AS src, type(r) AS rel, nb.name AS tgt, coalesce(r.note, '') AS note
                    LIMIT 15
                    """,
                    cids=[c["chunk_id"] for _, c in chunks],
                    crop=(crop_hint or "").strip().casefold(),
                )
                for row in gres:
                    line = f"{row['src']} — {REL_VI.get(row['rel'], row['rel'])} — {row['tgt']}"
                    if row["note"]:
                        line += f" ({row['note']})"
                    facts.append(line)
        return chunks, facts

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        crop_hint: str | None = None,
        mode: str = "hybrid",
    ) -> tuple[list[tuple[float, dict]], list[str]]:
        k = top_k or self.settings.top_k_vector
        if self.use_neo4j:
            try:
                return self._retrieve_neo4j(query, k, mode, crop_hint)
            except Exception:
                self.backend = "local (fallback)"
        self._ensure_local()
        assert self._local_vec is not None and self._local_graph is not None
        chunks = self._local_vec.search(query, top_k=k, crop_hint=crop_hint, settings=self.settings)
        facts = self._local_graph.get_facts([c["chunk_id"] for _, c in chunks], query, crop_hint=crop_hint) if mode == "hybrid" else []
        return chunks, facts

    def ask(
        self,
        question: str,
        *,
        mode: str = "hybrid",
        crop_hint: str | None = None,
        top_k: int | None = None,
        detected_context: dict | None = None,
        recent_questions: tuple[str, ...] = (),
    ) -> dict:
        det_crop = detected_context.get("crop") if detected_context else None
        det_cond = detected_context.get("condition") if detected_context else None
        effective_crop = crop_hint or det_crop

        search_query = question
        if detected_context and det_crop and det_cond:
            search_query = f"{det_crop} {det_cond} {question}"

        chunks, facts = self.retrieve(search_query, top_k=top_k, crop_hint=effective_crop, mode=mode)
        tomato_facts = load_tomato_kg_facts(effective_crop, det_cond, question)
        all_facts = list(dict.fromkeys(tomato_facts + facts))

        sources: list[str] = []
        passages: list[str] = []
        for idx, (score, c) in enumerate(chunks, start=1):
            label = f"{c['doc_id']} (trang {c['page']})"
            if label not in sources:
                sources.append(label)
            passages.append(f"[{idx}] {label} [score={score:.2f}]:\n{c['text']}")
        if tomato_facts:
            sources.insert(0, "Đồ thị Tri thức Cà chua (TT 25/2024/TT-BNNPTNT)")

        det_block = ""
        if detected_context and det_crop:
            det_block = (
                f"=== KẾT QUẢ NHẬN DIỆN ẢNH (YOLO) ===\n"
                f"- Cây trồng: {det_crop}\n"
                f"- Tình trạng dự đoán: {det_cond or 'Chưa rõ'} (độ tin cậy: {detected_context.get('confidence', 'N/A')})\n"
                "Đây là dự đoán từ ảnh. Chỉ gắn mã [E01], [E02] cho thông tin lấy từ tài liệu.\n\n"
            )
        hist_block = ""
        if recent_questions:
            hist_block = "=== CÂU HỎI GẦN ĐÂY ===\n" + "\n".join(f"- {q[:300]}" for q in recent_questions[-3:]) + "\n\n"

        graph_block = "\n".join(f"- {f}" for f in all_facts) if all_facts else "(Không có thêm tri thức đồ thị trực tiếp)"
        passage_block = "\n\n".join(
            f"[E{idx:02d}] {chunk['text']}" for idx, (_, chunk) in enumerate(chunks, 1)
        ) or "(Không tìm thấy đoạn tài liệu phù hợp)"
        user_prompt = (
            f"{det_block}{hist_block}"
            f"=== TRI THỨC ĐỒ THỊ ===\n{graph_block}\n\n"
            f"=== NGỮ CẢNH TÀI LIỆU ===\n{passage_block}\n\n"
            f"Câu hỏi: {question}\nHãy trả lời hoàn toàn bằng tiếng Việt. Nếu hỏi nhận diện bệnh, "
            "nêu dự đoán từ ảnh rồi dịch sát nghĩa các dấu hiệu trong đoạn tài liệu liên quan. "
            "Chỉ nêu màu sắc, hình dạng và vị trí được ghi trong đoạn đó. Không thêm kiến thức bên ngoài."
        )

        answer = ollama_chat(
            [{"role": "system", "content": QA_SYSTEM_PROMPT}, {"role": "user", "content": user_prompt}],
            model=self.settings.ollama_chat_model,
            host=self.settings.ollama_host,
            temperature=0.2,
        )
        if _has_english_prose(answer):
            answer = ollama_chat(
                [
                    {"role": "system", "content": (
                        "Dịch toàn bộ phần tiếng Anh trong văn bản sang tiếng Việt tự nhiên. "
                        "Giữ nguyên các số liệu, mã nguồn [E01], tên khoa học và nội dung tiếng Việt. "
                        "Chỉ xuất bản dịch, không bổ sung thông tin."
                    )},
                    {"role": "user", "content": answer},
                ],
                model=self.settings.ollama_chat_model,
                host=self.settings.ollama_host,
                temperature=0,
            )
        if det_cond == "Gỉ sắt thường" and "pustules" in passage_block.casefold():
            answer = re.sub(r"\bcommon rust\b", "gỉ sắt thường", answer, flags=re.I)
            answer = answer.replace("đốm cao vút", "đốm nổi")
            answer = re.sub(r"\((?:trụ bần|trùm bào tử|pustules)\)", "(ổ bào tử)", answer)
        cited = {int(n) for n in re.findall(r"\[E(\d+)\]", answer)}
        references = [
            f"[E{i:02d}] {c['doc_id']} (trang {c['page']})"
            for i, (_, c) in enumerate(chunks, 1) if i in cited
        ]
        if sources and "nguồn tham khảo" not in answer.casefold():
            answer = f"{answer}\n\nNguồn tham khảo: {', '.join(references or sources[:4])}"

        return {
            "question": question,
            "answer": answer,
            "backend": self.backend,
            "mode": mode,
            "chunks": chunks,
            "graph_facts": all_facts,
            "facts": all_facts,
            "passages": passages,
            "sources": sources,
            "fallback": False,
        }


def check_doc_connections(settings: DocRAGSettings | None = None) -> bool:
    cfg = settings or load_doc_settings()

    print(f"[1/3] Tài liệu: {cfg.docs_dir}")
    ok_docs = cfg.docs_dir.exists()
    if ok_docs:
        files = [p for p in cfg.docs_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]
        ok_docs = len(files) > 0
        print(f"  ✅ {len(files)} file hợp lệ: {dict(Counter(p.suffix.lower() for p in files))}")
    else:
        print("  ❌ Không tìm thấy thư mục tài liệu.")

    print(f"\n[2/3] Ollama: {cfg.ollama_host}")
    ok_ollama = True
    try:
        reply = ollama_chat(
            [{"role": "user", "content": "Trả lời đúng 2 từ: Xin chào"}],
            model=cfg.ollama_chat_model,
            host=cfg.ollama_host,
            timeout=60,
        )
        print(f"  ✅ Chat ({cfg.ollama_chat_model}): {reply!r}")
    except OllamaError as exc:
        print(f"  ❌ Chat ({cfg.ollama_chat_model}): {exc}")
        ok_ollama = False
    try:
        dim = int(ollama_embed(["Bệnh mốc sương trên cà chua"], model=cfg.ollama_embed_model, host=cfg.ollama_host).shape[1])
        print(f"  ✅ Embed ({cfg.ollama_embed_model}): dim={dim}")
    except OllamaError as exc:
        print(f"  ❌ Embed ({cfg.ollama_embed_model}): {exc}")
        ok_ollama = False

    print(f"\n[3/3] Neo4j AuraDB: {cfg.neo4j_uri}")
    ok_neo4j = False
    if not cfg.neo4j_configured:
        print("  ⚠️  Chưa điền NEO4J_URI / NEO4J_PASSWORD vào .env")
    else:
        try:
            with neo4j_session(cfg.neo4j_uri, cfg.neo4j_username, cfg.neo4j_password, cfg.neo4j_database) as session:
                n = session.run("MATCH (n) RETURN count(n) AS cnt").single()["cnt"]
            print(f"  ✅ Kết nối thành công ({n} nodes)")
            ok_neo4j = True
        except Exception as exc:
            print(f"  ❌ Lỗi kết nối: {exc}")

    return ok_docs and ok_ollama and ok_neo4j
