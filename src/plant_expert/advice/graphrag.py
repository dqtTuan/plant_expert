"""Route questions and synthesize answers from graph facts and manuals."""
import networkx as nx

from plant_expert.advice.model_api import OllamaError, ollama_embed, ollama_generate
from plant_expert.data.neo4j import disease_subgraph
from plant_expert.advice.prompts import RETRIEVAL_REQUEST, build_prompt, build_routing_prompt
from plant_expert.advice.retrieval import MANUAL_DIR, VectorIndex, char_ngram_embed, facts, subgraph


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
    *,
    recent_questions: tuple[str, ...] = (),
) -> dict:
    question = question.strip()
    if not question and disease_id is not None and kg is not None:
        return advise("Có thể xử lý bệnh này thế nào?", disease_id, kg, G, index)

    greeting = " ".join(question.casefold().strip("!?.…").split())
    if greeting in {"xin chào", "chào", "chào bạn", "xin chao", "hello", "hi"}:
        answer = "Xin chào!"
    else:
        try:
            answer = ollama_generate(build_routing_prompt(question, recent_questions))
        except OllamaError:
            answer = "Chưa gọi được mô hình trên Ollama. Kiểm tra Ollama hoặc chọn Xem hướng xử lý để đọc dữ kiện từ đồ thị."
        if answer == RETRIEVAL_REQUEST:
            if disease_id is not None and kg is not None:
                return advise(question, disease_id, kg, G, index)
            answer = "Bạn hãy tải ảnh lá và hoàn tất chẩn đoán để mình tư vấn cho cây này."
    return {"answer": answer, "facts": [], "passages": [], "context": "", "fallback": False}


def advise(
    question: str,
    disease_id: str,
    kg: dict,
    G: nx.MultiDiGraph | None,
    index: VectorIndex | None,
    generate=ollama_generate,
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
    except OllamaError:
        ans = offline_fallback_generate(disease_vi, fact_lines, passages)
        used_fallback = True
    return {"answer": ans, "facts": fact_lines, "passages": passages, "context": context, "fallback": used_fallback}
