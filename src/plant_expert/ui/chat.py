"""Streamlit chat transcript, message composer, and unified GraphRAG connection."""
from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from uuid import uuid4

import streamlit as st

from plant_expert.advice import graphrag
from plant_expert.advice.doc_rag import DocGraphRAGPipeline
from plant_expert.advice.model_api import OllamaError
from plant_expert.data.chat_history import append_turn, load_turns
from plant_expert.data.doc_config import load_doc_settings

GREETINGS = {"xin chào", "chào", "chào bạn", "xin chao", "hello", "hi"}


@st.cache_resource
def _get_doc_pipeline(force_local: bool = False) -> DocGraphRAGPipeline:
    return DocGraphRAGPipeline(force_local=force_local)


def show_answer(advice: dict) -> None:
    with st.chat_message("assistant"):
        st.markdown(advice["answer"])
        if advice.get("fallback"):
            st.caption("Đang hiển thị dữ liệu truy xuất trực tiếp vì mô hình Ollama chưa khả dụng.")
        if advice.get("facts") or advice.get("passages"):
            with st.expander("Căn cứ từ đồ thị và tài liệu PDF"):
                if advice.get("facts"):
                    st.markdown("**Tri thức đồ thị (Knowledge Graph):**")
                    for fact in advice["facts"]:
                        st.write(f"- {fact}")
                if advice.get("passages"):
                    st.markdown("**Đoạn tài liệu PDF khớp nhất:**")
                    for passage in advice["passages"]:
                        st.caption(passage[:600] + ("..." if len(passage) > 600 else ""))


def _answer_turn(
    question: str,
    recent_questions: tuple[str, ...],
    *,
    use_doc_rag: bool,
    rag_mode: str,
    crop_filter: str | None,
    top_k: int,
    detected_context: dict | None,
) -> dict:
    greeting = " ".join(question.casefold().strip("!?.…").split())
    if greeting in GREETINGS:
        return {"answer": "Xin chào! Bạn cần hỏi về cây trồng hay bệnh nào?", "facts": [], "passages": [], "fallback": False}

    if use_doc_rag:
        settings = load_doc_settings()
        if settings.vectors_path.exists() or settings.neo4j_configured:
            try:
                pipe = _get_doc_pipeline()
                return pipe.ask(
                    question,
                    mode=rag_mode,
                    crop_hint=crop_filter,
                    top_k=top_k,
                    detected_context=detected_context,
                    recent_questions=recent_questions,
                )
            except OllamaError:
                return {
                    "answer": "Chưa gọi được mô hình trên Ollama. Hãy kiểm tra Ollama rồi thử lại.",
                    "facts": [],
                    "passages": [],
                    "fallback": True,
                }

    return graphrag.answer_question(question, recent_questions=recent_questions)


def render_chat(
    db_path: Path,
    *,
    use_doc_rag: bool | None = None,
    rag_mode: str = "hybrid",
    crop_filter: str | None = None,
    top_k: int = 5,
) -> None:
    st.subheader("Hỏi đáp")
    if use_doc_rag is None:
        use_doc_rag = os.getenv("PLANT_USE_DOC_RAG", "1").strip() != "0"

    detected = st.session_state.get("last_detection")
    if detected:
        st.success(
            f"📷 Đang gắn ngữ cảnh ảnh: **{detected['crop']}** — **{detected['condition']}** ({detected['confidence']}). "
            "Bạn có thể hỏi thẳng về cách nhận diện hoặc xử lý bệnh này!"
        )

    chat_id = st.query_params.get("chat", "")
    if not re.fullmatch(r"[0-9a-f]{32}", chat_id):
        chat_id = uuid4().hex
        st.query_params["chat"] = chat_id

    history = load_turns(db_path, chat_id)

    transcript = st.container(height=420 if history else "content", border=False, autoscroll=True)
    with transcript:
        if not history:
            st.write("Bạn muốn hỏi gì về cây trồng?")
        for question, advice in history:
            st.chat_message("user").text(question)
            show_answer(advice)

    question = (st.chat_input("Nhập câu hỏi về bệnh cây trồng...") or "").strip()
    if question:
        recent_questions = tuple(previous for previous, _ in history[-4:])
        with transcript:
            st.chat_message("user").text(question)
            with st.spinner("Đang truy xuất tài liệu + đồ thị tri thức và trả lời..."):
                advice = _answer_turn(
                    question,
                    recent_questions,
                    use_doc_rag=use_doc_rag,
                    rag_mode=rag_mode,
                    crop_filter=crop_filter,
                    top_k=top_k,
                    detected_context=detected,
                )
            show_answer(advice)
        try:
            append_turn(db_path, chat_id, question, advice)
        except sqlite3.Error:
            st.error("Tin nhắn này chưa được lưu vào lịch sử.")
