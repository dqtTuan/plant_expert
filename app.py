"""Streamlit app for image diagnosis, active questions and Agricultural GraphRAG."""
import hashlib
import os
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from plant_expert import bayes, graphrag, vision
from plant_expert.kg import likelihood_matrix, load_kg
from neo4j.exceptions import DriverError, Neo4jError

import streamlit as st

ROOT = Path(__file__).resolve().parent

st.set_page_config(page_title="Chẩn đoán bệnh cà chua")
st.title("Chẩn đoán bệnh cà chua")


@st.cache_resource
def load_resources(artifacts_dir):
    model, cfg = vision.load(artifacts_dir)
    kg = load_kg(ROOT / "kg/kg.json")
    index_path = ROOT / "kg/index.npz"
    index = graphrag.VectorIndex.load(index_path) if index_path.exists() else None
    return model, cfg, kg, None, index


artifacts_dir = Path(os.environ.get("PLANT_ARTIFACTS", ROOT / "artifacts"))
if not all((artifacts_dir / name).is_file() for name in ("model.pt", "config.json")):
    st.error(f"Thiếu model.pt hoặc config.json trong {artifacts_dir}. Xem README để huấn luyện hoặc tạo checkpoint demo.")
    st.stop()

model, cfg, kg, graph, index = load_resources(artifacts_dir)
classes = cfg["classes"]
tau = float(cfg["tau"])
_, likelihoods = likelihood_matrix(kg, classes)
symptoms = kg["context_symptoms"]
diseases = {d["id"]: d["name_vi"] for d in kg["diseases"]}

if cfg.get("bootstrap"):
    st.warning("Checkpoint demo chưa được huấn luyện. Kết quả chỉ dùng để thử luồng ứng dụng.")

st.subheader("1. Phân tích ảnh")
upload = st.file_uploader("Tải ảnh lá cà chua", type=["jpg", "jpeg", "png"])
samples = sorted((ROOT / "samples").glob("*.png"))
sample = st.selectbox("Hoặc chọn ảnh mẫu", samples, index=None, format_func=lambda p: p.name) if upload is None else None
if upload is None and sample is None:
    st.stop()

image_key = hashlib.sha256(upload.getvalue()).hexdigest() if upload is not None else sample
if st.session_state.get("image_key") != image_key:
    try:
        with Image.open(upload if upload is not None else sample) as source:
            image = source.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("Không đọc được ảnh. Hãy chọn ảnh JPEG hoặc PNG hợp lệ.")
        st.stop()
    with st.spinner("Đang phân tích ảnh với 20 lượt MC Dropout..."):
        diagnosis = vision.diagnose(model, cfg, image)
    st.session_state.update(image_key=image_key, image=image, diagnosis=diagnosis, advice=None)
    st.session_state.dialogue = bayes.start(diagnosis["p_mean"], diagnosis["H"], tau)

st.image(st.session_state.image, width=280)
diagnosis = st.session_state.diagnosis
st.caption(f"MC Dropout (T=20) · Entropy {diagnosis['H']:.3f} · Ngưỡng {tau:.3f} · MI {diagnosis['MI']:.3f}")

st.subheader("2. Hỏi triệu chứng")
dialogue = st.session_state.dialogue
if st.button("Đặt lại hỏi đáp"):
    st.session_state.dialogue = bayes.start(diagnosis["p_mean"], diagnosis["H"], tau)
    st.session_state.advice = None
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
    st.stop()

class_idx, probability, confirmed = bayes.final(dialogue)
disease_id = classes[class_idx]
result = f"{diseases[disease_id]} ({probability:.1%})"
if confirmed:
    st.success(f"Kết quả chẩn đoán: {result}")
else:
    st.warning(f"Ứng viên có xác suất cao nhất, chưa đủ bằng chứng: {result}")

st.subheader("3. Agricultural GraphRAG")
with st.form("advice_form"):
    query = st.text_input("Câu hỏi về chăm sóc hoặc xử lý bệnh", placeholder="Có thể xử lý bệnh này thế nào?")
    submitted = st.form_submit_button("Tra cứu")
if submitted:
    st.session_state.advice = None
    with st.spinner("Đang tra cứu đồ thị, cẩm nang và tổng hợp câu trả lời..."):
        try:
            st.session_state.advice = graphrag.advise(
                query.strip() or "Có thể xử lý bệnh này thế nào?", disease_id, kg, graph, index
            )
        except (DriverError, Neo4jError, ValueError) as exc:
            st.error(f"Không đọc được đồ thị từ Neo4j. Kiểm tra kết nối và dữ liệu đã nhập. Chi tiết: {exc}")

if advice := st.session_state.advice:
    if advice["fallback"]:
        st.caption("Gemini chưa được cấu hình hoặc không trả về câu trả lời. Đang hiển thị dữ liệu truy xuất trực tiếp.")
    st.markdown(advice["answer"])
    if advice["facts"] or advice["passages"]:
        with st.expander("Căn cứ từ đồ thị con và cẩm nang"):
            for fact in advice["facts"]:
                st.write(f"- {fact}")
            for passage in advice["passages"]:
                st.write(passage)
