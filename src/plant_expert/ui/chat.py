"""Streamlit chat transcript, message composer, and conversation URL."""
import re
import sqlite3
from pathlib import Path
from uuid import uuid4

import streamlit as st
from neo4j.exceptions import DriverError, Neo4jError

from plant_expert.advice import graphrag
from plant_expert.data.chat_history import append_turn, load_turns


def show_answer(advice):
    with st.chat_message("assistant"):
        st.markdown(advice["answer"])
        if advice.get("fallback"):
            st.caption("Đang hiển thị dữ liệu truy xuất trực tiếp vì mô hình Ollama chưa khả dụng.")
        if advice.get("facts") or advice.get("passages"):
            with st.expander("Căn cứ từ đồ thị và cẩm nang"):
                for fact in advice["facts"]:
                    st.write(f"- {fact}")
                for passage in advice["passages"]:
                    st.write(passage)


def render_chat(diagnosis, db_path: Path):
    st.subheader("Hỏi đáp")
    chat_id = st.query_params.get("chat", "")
    if not re.fullmatch(r"[0-9a-f]{32}", chat_id):
        chat_id = uuid4().hex
        st.query_params["chat"] = chat_id

    history = load_turns(db_path, chat_id)

    transcript = st.container(height=380 if history else "content", border=False, autoscroll=True)
    with transcript:
        if not history:
            st.write("Bạn muốn hỏi gì về cây trồng?")
        for question, advice in history:
            st.chat_message("user").text(question)
            show_answer(advice)

    confirmed = diagnosis is not None and diagnosis.confirmed_id is not None
    if not confirmed:
        st.caption("Bạn có thể hỏi về các loại cây. Tư vấn riêng cho ảnh lá cà chua cần kết quả chẩn đoán đã xác nhận.")
    treatment = confirmed and diagnosis.confirmed_id != "healthy" and st.button("Xem hướng xử lý")
    message = st.chat_input("Nhập tin nhắn")
    question = "Có thể xử lý bệnh này thế nào?" if treatment else (message or "").strip()
    if question:
        context = (None, None, None, None)
        if confirmed:
            graph = None if diagnosis.use_neo4j else diagnosis.local_graph
            context = (diagnosis.confirmed_id, diagnosis.kg, graph, diagnosis.index)
        recent_questions = tuple(previous for previous, _ in history[-4:])
        with transcript:
            st.chat_message("user").text(question)
            with st.spinner("Đang trả lời..."):
                try:
                    advice = graphrag.answer_question(
                        "" if treatment else question, *context, recent_questions=recent_questions
                    )
                except (DriverError, Neo4jError, ValueError):
                    advice = {"answer": "Chưa truy xuất được dữ liệu chẩn đoán từ Neo4j. Bạn có thể thử lại sau."}
            show_answer(advice)
        try:
            append_turn(db_path, chat_id, question, advice)
        except sqlite3.Error:
            st.error("Tin nhắn này chưa được lưu vào lịch sử.")
