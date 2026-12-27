"""Streamlit chat transcript, message composer, history sidebar, and unified GraphRAG connection."""
from __future__ import annotations

import html
import os
import re
import sqlite3
from pathlib import Path
from uuid import uuid4

import streamlit as st

from plant_expert.advice import graphrag
from plant_expert.advice.doc_rag import DocGraphRAGPipeline
from plant_expert.advice.model_api import OllamaError
from plant_expert.data.chat_history import (
    append_turn,
    delete_conversation,
    list_conversations,
    load_turns,
)
from plant_expert.data.doc_config import load_doc_settings
from plant_expert.ui.theme import render_panel_header

GREETINGS = {"xin chào", "chào", "chào bạn", "xin chao", "hello", "hi"}

DEFAULT_QUICK_PROMPTS = [
    "Cà chua bị mốc sương xử lý như thế nào?",
    "Dấu hiệu nhận biết bệnh đốm vòng sớm trên cà chua?",
    "Cách phòng trừ bệnh xoăn vàng lá hiệu quả?",
    "Hoạt chất nào trị bệnh phấn trắng an toàn?",
]


@st.cache_resource
def _get_doc_pipeline(force_local: bool = False) -> DocGraphRAGPipeline:
    return DocGraphRAGPipeline(force_local=force_local)


def show_answer(advice: dict) -> None:
    with st.chat_message("assistant"):
        st.markdown(advice["answer"])
        if advice.get("fallback"):
            st.caption("Đang hiển thị dữ liệu truy xuất trực tiếp vì mô hình Ollama chưa khả dụng.")
        if advice.get("facts") or advice.get("passages"):
            with st.expander("Căn cứ từ đồ thị tri thức và tài liệu PDF"):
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


def _render_quick_prompts(detected: dict | None) -> str | None:
    if detected:
        crop = detected["crop"]
        condition = detected["condition"]
        prompts = [
            f"Cách xử lý {condition} trên {crop}?",
            f"Biện pháp phòng ngừa {condition} cho vườn {crop}?",
        ]
    else:
        prompts = DEFAULT_QUICK_PROMPTS

    cols = st.columns(2, gap="small")
    for idx, prompt in enumerate(prompts):
        with cols[idx % 2]:
            if st.button(prompt, key=f"quick_prompt_{idx}", width="stretch"):
                return prompt
    return None


def _short_title(text: str, limit: int = 34) -> str:
    clean = " ".join(text.split())
    return clean if len(clean) <= limit else clean[: limit - 1].rstrip() + "…"


def _render_history_sidebar(db_path: Path, active_chat_id: str) -> None:
    conversations = list_conversations(db_path, limit=25)
    st.markdown(
        f"""
        <div class="history-panel-header">
            <div class="history-panel-title">Lịch sử chat</div>
            <span class="history-count-badge">{len(conversations)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Cuộc trò chuyện mới", key="history_new_chat", type="primary", width="stretch"):
        st.query_params["chat"] = uuid4().hex
        st.rerun()

    if not conversations:
        st.markdown(
            """
            <div class="history-empty">
                Chưa có lịch sử hỏi đáp nào.<br>
                Các cuộc trò chuyện sẽ tự động lưu tại đây.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    with st.container(height=420, border=False):
        for conv in conversations:
            cid = conv["chat_id"]
            is_active = cid == active_chat_id
            label = _short_title(conv["title"])
            help_text = f"{conv['title']} ({conv['turn_count']} lượt hỏi đáp)"
            item_col, del_col = st.columns([4.6, 1.4], gap="small")
            with item_col:
                if st.button(
                    label,
                    key=f"open_chat_{cid}",
                    type="primary" if is_active else "secondary",
                    help=help_text,
                    width="stretch",
                ):
                    if not is_active:
                        st.query_params["chat"] = cid
                        st.rerun()
            with del_col:
                if st.button(
                    "Xóa",
                    key=f"del_chat_{cid}",
                    help="Xóa cuộc trò chuyện này",
                    width="stretch",
                ):
                    delete_conversation(db_path, cid)
                    if is_active:
                        st.query_params["chat"] = uuid4().hex
                    st.rerun()


def render_chat(
    db_path: Path,
    *,
    use_doc_rag: bool | None = None,
    rag_mode: str = "hybrid",
    crop_filter: str | None = None,
    top_k: int = 5,
) -> None:
    if use_doc_rag is None:
        use_doc_rag = os.getenv("PLANT_USE_DOC_RAG", "1").strip() != "0"

    chat_id = st.query_params.get("chat", "")
    if not re.fullmatch(r"[0-9a-f]{32}", chat_id):
        chat_id = uuid4().hex
        st.query_params["chat"] = chat_id

    chat_col, history_col = st.columns([3.3, 1.45], gap="medium")

    with chat_col:
        render_panel_header(
            "Hỏi đáp kỹ thuật",
            "Đặt câu hỏi về triệu chứng bệnh hại, thuốc bảo vệ thực vật, cách phòng trừ và chăm sóc cây trồng.",
        )

        detected = st.session_state.get("last_detection")
        if detected:
            crop = html.escape(detected["crop"])
            condition = html.escape(detected["condition"])
            confidence = html.escape(detected["confidence"])
            st.markdown(
                f"""
                <div class="context-banner">
                    <strong>Ngữ cảnh từ ảnh lá:</strong> {crop} — <strong>{condition}</strong> ({confidence}).
                    Bạn có thể hỏi trực tiếp cách nhận diện hoặc phòng trừ bệnh này.
                </div>
                """,
                unsafe_allow_html=True,
            )

        history = load_turns(db_path, chat_id)

        selected_quick_prompt = None
        transcript = st.container(height=450 if history else "content", border=False, autoscroll=True)
        with transcript:
            if not history:
                st.markdown(
                    """
                    <div class="chat-welcome">
                        <h4>Bắt đầu cuộc trò chuyện</h4>
                        <p>
                            Chọn một câu hỏi gợi ý bên dưới hoặc nhập tình trạng cây trồng vào ô chat.
                            Hệ thống sẽ tra cứu tài liệu kỹ thuật và đồ thị tri thức để tư vấn chi tiết.
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                selected_quick_prompt = _render_quick_prompts(detected)
            for question, advice in history:
                st.chat_message("user").text(question)
                show_answer(advice)

        if history and detected:
            selected_quick_prompt = _render_quick_prompts(detected)

        typed_question = (st.chat_input("Nhập câu hỏi về bệnh cây trồng, phân bón, thuốc BVTV...") or "").strip()
        question = typed_question or selected_quick_prompt or ""
        if question:
            recent_questions = tuple(previous for previous, _ in history[-4:])
            with transcript:
                st.chat_message("user").text(question)
                with st.spinner("Đang tra cứu tài liệu kỹ thuật và đồ thị tri thức..."):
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
            if selected_quick_prompt:
                st.rerun()

    with history_col:
        _render_history_sidebar(db_path, chat_id)
