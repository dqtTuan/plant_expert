"""Agricultural GraphRAG: subgraph extraction, vector search, and Gemini synthesis."""
import json
import os
import urllib.request
import zlib
from pathlib import Path

import networkx as nx
import numpy as np

from plant_expert.neo4j import disease_subgraph

MANUAL_DIR = Path(__file__).resolve().parents[1] / "kg/manual"


class OllamaError(RuntimeError):
    pass


class GeminiError(RuntimeError):
    pass


def _post_json(url: str, payload: dict, timeout: int = 300, headers: dict | None = None) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def gemini_generate(prompt: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise GeminiError("Chưa cấu hình GEMINI_API_KEY.")

    try:
        res = _post_json(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent",
            {"contents": [{"parts": [{"text": prompt}]}]},
            timeout=60,
            headers={"x-goog-api-key": api_key},
        )
        parts = res["candidates"][0]["content"]["parts"]
        answer = "".join(part.get("text", "") for part in parts if not part.get("thought")).strip()
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise GeminiError("Gemini không trả về câu trả lời hợp lệ.") from exc
    if not answer:
        raise GeminiError("Gemini trả về câu trả lời rỗng.")
    return answer


def ollama_embed(texts: list[str], model: str = "bge-m3", host: str = "http://localhost:11434") -> np.ndarray:
    url = f"{host.rstrip('/')}/api/embed"
    try:
        res = _post_json(url, {"model": model, "input": texts})
    except OSError as exc:
        raise OllamaError(
            f"Không kết nối được Ollama tại {url}. Hãy chạy `ollama serve` và `ollama pull {model}`. Chi tiết: {exc}"
        ) from exc
    arr = np.asarray(res["embeddings"], dtype=float)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def char_ngram_embed(texts: list[str], dim: int = 256) -> np.ndarray:
    """Deterministic offline 3-gram embedding fallback when Ollama bge-m3 is unavailable."""
    vecs = np.zeros((len(texts), dim), dtype=float)
    for i, t in enumerate(texts):
        s = t.lower()
        for j in range(max(len(s) - 2, 1)):
            h = zlib.crc32(s[j:j + 3].encode("utf-8")) % dim
            vecs[i, h] += 1.0
        n = np.linalg.norm(vecs[i]) or 1.0
        vecs[i] /= n
    return vecs


def subgraph(G: nx.MultiDiGraph, disease_id: str, hops: int = 2) -> nx.MultiDiGraph:
    root = f"disease:{disease_id}"
    if root not in G:
        return nx.MultiDiGraph()
    ego = nx.ego_graph(G, root, radius=hops)
    keep = [n for n in ego.nodes if not n.startswith("context:")]
    return G.subgraph(keep).copy()


def facts(sub: nx.MultiDiGraph, disease_id: str) -> list[str]:
    root = f"disease:{disease_id}"
    if root not in sub:
        return []
    d_label = sub.nodes[root].get("label", disease_id)
    out = []
    for u, v, data in sub.edges(data=True):
        rel = data.get("rel")
        if u == root and rel == "CAUSED_BY":
            out.append(f"{d_label} do tác nhân {sub.nodes[v]['label']} gây ra.")
        elif u == root and rel == "HAS_VISUAL_SIGN":
            out.append(f"Triệu chứng nhận diện của {d_label}: {sub.nodes[v]['label']}.")
        elif u == root and rel == "TREATED_BY":
            ing_name = sub.nodes[v]["label"]
            dose = data.get("dose") or "theo hướng dẫn trên nhãn sản phẩm"
            phi = f"{data['phi_days']} ngày" if data.get("phi_days") is not None else "theo hướng dẫn trên nhãn sản phẩm"
            src = data.get("source", "")
            out.append(
                f"Hoạt chất điều trị {d_label}: {ing_name} | Liều lượng: {dose} | Thời gian cách ly: {phi} (Nguồn: {src})."
            )
        elif rel == "RESTRICTED_WITH":
            subj = sub.nodes[u]["label"]
            out.append(f"CẢNH BÁO: [{subj}] {sub.nodes[v]['label']}")
    return out


class VectorIndex:
    def __init__(self, chunks: list[str], classes: list[str], vecs: np.ndarray):
        self.chunks = chunks
        self.classes = classes
        self.vecs = vecs

    @classmethod
    def build(cls, manual_dir: str | Path = "kg/manual", embed=ollama_embed) -> "VectorIndex":
        chunks, classes = [], []
        for p in sorted(Path(manual_dir).glob("*.md")):
            cid = p.stem
            for para in p.read_text(encoding="utf-8").split("\n\n"):
                s = para.strip()
                if s and not s.startswith("# "):
                    chunks.append(f"[{cid}] {s}")
                    classes.append(cid)
        vecs = embed(chunks) if chunks else np.zeros((0, 1), dtype=float)
        return cls(chunks, classes, vecs)

    def save(self, path: str = "kg/index.npz") -> None:
        np.savez(path, chunks=np.array(self.chunks, dtype=object),
                 classes=np.array(self.classes, dtype=object), vecs=self.vecs)

    @classmethod
    def load(cls, path: str = "kg/index.npz") -> "VectorIndex":
        d = np.load(path, allow_pickle=True)
        return cls(d["chunks"].tolist(), d["classes"].tolist(), d["vecs"])

    def search(self, query: str, k: int = 4, embed=ollama_embed, disease_id: str | None = None) -> list[str]:
        candidates = [i for i, cid in enumerate(self.classes) if disease_id is None or cid == disease_id]
        if not candidates:
            return []
        qv = embed([query])[0]
        if qv.shape[0] != self.vecs.shape[1]:
            raise OllamaError(
                f"Kích thước vector truy vấn ({qv.shape[0]}) khác chỉ mục ({self.vecs.shape[1]}). "
                "Hãy chạy lại `python scripts/build_index.py` sau khi bật Ollama."
            )
        scores = self.vecs[candidates] @ qv
        top = np.argsort(-scores)[:k]
        return [self.chunks[candidates[i]] for i in top]


def build_prompt(question: str, disease_vi: str, fact_lines: list[str], passages: list[str]) -> str:
    ctx_facts = "\n".join(f"- {f}" for f in fact_lines)
    ctx_pass = "\n\n".join(passages)
    return (
        f"Bạn là chuyên gia bảo vệ thực vật. Bệnh cần tra cứu trên cây cà chua: {disease_vi}.\n\n"
        f"=== TRI THỨC ĐỒ THỊ ===\n{ctx_facts}\n\n"
        f"=== CẨM NANG KHUYẾN NÔNG ===\n{ctx_pass}\n\n"
        f"Câu hỏi của nông dân: {question}\n\n"
        "YÊU CẦU BẮT BUỘC:\n"
        "1. Trả lời trực tiếp và chi tiết bằng tiếng Việt trong phạm vi câu hỏi. "
        "Với câu hỏi nhận diện, mô tả các dấu hiệu và vị trí cần quan sát nếu dữ liệu có nêu. "
        "Với câu hỏi chăm sóc hoặc xử lý bệnh, trình bày theo các bước và giải thích cách làm, "
        "thời điểm áp dụng và dấu hiệu cần theo dõi khi có căn cứ. "
        "Nếu người dùng chỉ hỏi tên cây, chỉ nêu tên cây. "
        "Nếu dữ liệu chưa đủ, nêu rõ phần còn thiếu. Bỏ lời chào và nội dung ngoài câu hỏi.\n"
        "2. Khi đề cập hoạt chất, liều lượng hoặc thời gian cách ly, dùng đúng dữ liệu trong TRI THỨC ĐỒ THỊ. "
        "Giữ nguyên cụm 'theo hướng dẫn trên nhãn sản phẩm' nếu đó là liều lượng được ghi.\n"
        "3. Khi tư vấn sử dụng một hoạt chất, kèm đầy đủ các cảnh báo chống chỉ định trong đồ thị liên quan đến hoạt chất đó. "
        "Với câu hỏi về cảnh báo, chỉ nêu các cảnh báo thuộc phạm vi câu hỏi."
    )


def offline_fallback_generate(disease_vi: str, fact_lines: list[str], passages: list[str]) -> str:
    treats = [f for f in fact_lines if not f.startswith("CẢNH BÁO:")]
    warns = [f for f in fact_lines if f.startswith("CẢNH BÁO:")]
    parts = [f"### Phác đồ điều trị (Trích xuất trực tiếp từ Đồ thị Tri thức) — {disease_vi}"]
    parts.extend(f"- {t}" for t in treats)
    parts.append("\n### Cảnh báo chống chỉ định")
    parts.extend(f"- {w}" for w in warns) if warns else parts.append("- Tuân thủ nguyên tắc 4 đúng và thời gian cách ly trên nhãn.")
    if passages:
        parts.append("\n### Trích đoạn cẩm nang khuyến nông")
        parts.append(passages[0])
    return "\n".join(parts)


def answer_question(
    question: str,
    disease_id: str | None,
    kg: dict | None,
    G: nx.MultiDiGraph | None,
    index: VectorIndex | None,
) -> dict:
    question = question.strip()
    if not question and disease_id is not None and kg is not None:
        return advise("Có thể xử lý bệnh này thế nào?", disease_id, kg, G, index)

    greeting = " ".join(question.casefold().strip("!?.…").split())
    if greeting in {"xin chào", "chào", "chào bạn", "xin chao", "hello", "hi"}:
        answer = "Xin chào!"
    else:
        try:
            answer = gemini_generate(
                "Trả lời tự nhiên và trực tiếp bằng tiếng Việt. "
                "Với lời chào, chỉ chào lại. Với câu hỏi ngoài chủ đề cây trồng, trả lời bình thường. "
                "Với câu hỏi chung về cây trồng, trả lời chi tiết trong phạm vi được hỏi. "
                "Khi hướng dẫn trồng hoặc chăm sóc, nêu các bước thực hiện, điều kiện áp dụng "
                "và giải thích lý do khi hữu ích. Nếu chỉ hỏi một thông tin cụ thể, trả lời đúng thông tin đó. "
                "Chỉ trả về đúng chữ TRUY_XUAT nếu câu hỏi cần kết quả chẩn đoán ảnh lá, "
                "hoặc hỏi về bệnh hay cách chăm sóc, xử lý cây cà chua đang được chẩn đoán. "
                "Ví dụ: 'Cách xử lý bệnh này?' → TRUY_XUAT.\n\n"
                f"Câu hỏi: {question}"
            )
        except GeminiError:
            answer = "Hiện chưa thể trả lời câu hỏi. Vui lòng thử lại khi Gemini khả dụng."
        if answer == "TRUY_XUAT":
            if disease_id is not None and kg is not None:
                return advise(question, disease_id, kg, G, index)
            answer = "Bạn hãy chọn ảnh lá và hoàn tất chẩn đoán ở thanh bên để mình tư vấn cho cây này."
    return {"answer": answer, "facts": [], "passages": [], "context": "", "fallback": False}


def advise(
    question: str,
    disease_id: str,
    kg: dict,
    G: nx.MultiDiGraph | None,
    index: VectorIndex | None,
    generate=gemini_generate,
    embed=ollama_embed,
) -> dict:
    if disease_id == "healthy":
        msg = "Cây cà chua hiện tại khỏe mạnh, không phát hiện dấu hiệu bệnh lý. Không cần phun thuốc bảo vệ thực vật; chỉ cần duy trì tưới nước, bón phân cân đối và thăm đồng định kỳ."
        return {"answer": msg, "facts": [], "passages": [], "context": msg, "fallback": False}
    d_obj = next(d for d in kg["diseases"] if d["id"] == disease_id)
    disease_vi = d_obj["name_vi"]
    sub = disease_subgraph(disease_id) if G is None else subgraph(G, disease_id, hops=2)
    fact_lines = facts(sub, disease_id)
    query = f"{disease_vi} {question}"
    if index is None:
        index = VectorIndex.build(MANUAL_DIR, embed=char_ngram_embed)
    query_embed = char_ngram_embed if index.vecs.shape[1] == 256 else embed
    try:
        passages = index.search(query, embed=query_embed, disease_id=disease_id)
    except OllamaError:
        offline_index = VectorIndex.build(MANUAL_DIR, embed=char_ngram_embed)
        passages = offline_index.search(query, embed=char_ngram_embed, disease_id=disease_id)

    context = "\n".join(fact_lines + passages)
    try:
        ans = generate(build_prompt(question, disease_vi, fact_lines, passages))
        used_fallback = False
    except GeminiError:
        ans = offline_fallback_generate(disease_vi, fact_lines, passages)
        used_fallback = True
    return {"answer": ans, "facts": fact_lines, "passages": passages, "context": context, "fallback": used_fallback}
