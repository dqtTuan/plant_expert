"""Streamlit app for image diagnosis, active questions and Agricultural GraphRAG."""
import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from PIL import Image, UnidentifiedImageError

from plant_expert import bayes, graphrag, vision
from plant_expert.kg import likelihood_matrix, load_kg
from neo4j.exceptions import DriverError, Neo4jError

import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Trợ lý cây trồng")


@st.cache_resource
def load_resources(artifacts_dir):
    model, cfg = vision.load(artifacts_dir)
    kg = load_kg(ROOT / "kg/kg.json")
    index_path = ROOT / "kg/index.npz"
    index = graphrag.VectorIndex.load(index_path) if index_path.exists() else None
    return model, cfg, kg, None, index


def diagnosis_context():
    artifacts_dir = Path(os.environ.get("PLANT_ARTIFACTS", ROOT / "artifacts"))
    if not all((artifacts_dir / name).is_file() for name in ("model.pt", "config.json")):
        st.error(f"Thiếu model.pt hoặc config.json trong {artifacts_dir}. Xem README để huấn luyện hoặc tạo checkpoint demo.")
        return None, None, None, None

    model, cfg, kg, graph, index = load_resources(artifacts_dir)
    classes = cfg["classes"]
    tau = float(cfg["tau"])
    _, likelihoods = likelihood_matrix(kg, classes)
    symptoms = kg["context_symptoms"]
    diseases = {d["id"]: d["name_vi"] for d in kg["diseases"]}

    if cfg.get("bootstrap"):
        st.warning("Checkpoint demo chưa được huấn luyện. Kết quả chỉ dùng để thử luồng ứng dụng.")

    st.header("Chẩn đoán cây cà chua")
    upload = st.file_uploader("Tải ảnh lá cà chua", type=["jpg", "jpeg", "png"])
    samples = sorted((ROOT / "samples").glob("*.png"))
    sample = st.selectbox("Hoặc chọn ảnh mẫu", samples, index=None, format_func=lambda p: p.name) if upload is None else None
    if upload is None and sample is None:
        return None, None, None, None

    image_key = hashlib.sha256(upload.getvalue()).hexdigest() if upload is not None else sample
    if st.session_state.get("image_key") != image_key:
        try:
            with Image.open(upload if upload is not None else sample) as source:
                image = source.convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            st.error("Không đọc được ảnh. Hãy chọn ảnh JPEG hoặc PNG hợp lệ.")
            return None, None, None, None
        with st.spinner("Đang phân tích ảnh với 20 lượt MC Dropout..."):
            diagnosis = vision.diagnose(model, cfg, image)
        st.session_state.update(image_key=image_key, image=image, diagnosis=diagnosis)
        st.session_state.dialogue = bayes.start(diagnosis["p_mean"], diagnosis["H"], tau)

    st.image(st.session_state.image, width="stretch")
    diagnosis = st.session_state.diagnosis
    st.caption(f"MC Dropout (T=20) · Entropy {diagnosis['H']:.3f} · Ngưỡng {tau:.3f} · MI {diagnosis['MI']:.3f}")

    st.subheader("Triệu chứng")
    dialogue = st.session_state.dialogue
    if st.button("Đặt lại hỏi đáp"):
        st.session_state.dialogue = bayes.start(diagnosis["p_mean"], diagnosis["H"], tau)
        st.rerun()

    labels = {"yes": "Có", "no": "Không", "unknown": "Không rõ"}
    for symptom, answer_code, _ in dialogue.history:
        st.write(f"{symptoms[symptom]['question_vi']} — {labels[answer_code]}")

    question = bayes.next_question(dialogue, likelihoods)
    if question is not None:
        gain = bayes.info_gain(dialogue.post, likelihoods[question, dialogue.cand])
        st.write(symptoms[question]["question_vi"])
        st.caption(f"Information Gain {gain:.3f}. Xác suất triệu chứng là ước lượng chuyên gia.")
        for column, (code, label) in zip(st.columns(3), labels.items()):
            if column.button(label, key=f"{image_key}_{question}_{code}"):
                st.session_state.dialogue = bayes.answer(dialogue, question, code, likelihoods)
                st.rerun()
        return None, None, None, None

    class_idx, probability, confirmed = bayes.final(dialogue)
    disease_id = classes[class_idx]
    result = f"{diseases[disease_id]} ({probability:.1%})"
    if confirmed:
        st.success(f"Kết quả chẩn đoán: {result}")
    else:
        st.warning(f"Ứng viên có xác suất cao nhất, chưa đủ bằng chứng: {result}")
    return disease_id, kg, graph, index


def show_answer(advice):
    with st.chat_message("assistant"):
        st.markdown(advice["answer"])
        if advice.get("fallback"):
            st.caption("Đang hiển thị dữ liệu truy xuất trực tiếp vì Gemini chưa khả dụng.")
        if advice.get("facts") or advice.get("passages"):
            with st.expander("Căn cứ từ đồ thị và cẩm nang"):
                for fact in advice["facts"]:
                    st.write(f"- {fact}")
                for passage in advice["passages"]:
                    st.write(passage)


with st.sidebar:
    diagnosis = diagnosis_context()

st.title("Trợ lý cây trồng")
chat_id = st.query_params.get("chat", "")
if not re.fullmatch(r"[0-9a-f]{32}", chat_id):
    chat_id = uuid4().hex
    st.query_params["chat"] = chat_id

db_path = Path(os.environ.get("PLANT_CHAT_DB", ROOT / "data/chat_history.sqlite3"))
db_path.parent.mkdir(parents=True, exist_ok=True)
with closing(sqlite3.connect(db_path, isolation_level=None)) as db:
    db.execute("""CREATE TABLE IF NOT EXISTS chat_turns (
        id INTEGER PRIMARY KEY, chat_id TEXT NOT NULL, question TEXT NOT NULL, advice TEXT NOT NULL
    )""")
    history = db.execute(
        "SELECT question, advice FROM chat_turns WHERE chat_id = ? ORDER BY id", (chat_id,)
    ).fetchall()

transcript = st.container(height=520, border=False, autoscroll=True)
with transcript:
    if not history:
        st.write("Bạn muốn hỏi gì về cây trồng?")
    for question, saved_advice in history:
        st.chat_message("user").text(question)
        show_answer(json.loads(saved_advice))

if (question := st.chat_input("Nhập tin nhắn")) and (question := question.strip()):
    with transcript:
        st.chat_message("user").text(question)
        with st.spinner("Đang trả lời..."):
            try:
                advice = graphrag.answer_question(question, *diagnosis)
            except (DriverError, Neo4jError, ValueError):
                advice = {"answer": "Chưa truy xuất được dữ liệu chẩn đoán từ Neo4j. Bạn có thể thử lại sau."}
        show_answer(advice)
    try:
        with closing(sqlite3.connect(db_path, isolation_level=None)) as db:
            db.execute(
                "INSERT INTO chat_turns (chat_id, question, advice) VALUES (?, ?, ?)",
                (chat_id, question, json.dumps(advice, ensure_ascii=False)),
            )
    except sqlite3.Error:
        st.error("Tin nhắn này chưa được lưu vào lịch sử.")
