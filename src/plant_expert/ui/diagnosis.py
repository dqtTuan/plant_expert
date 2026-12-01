"""Image diagnosis and symptom questionnaire in the Streamlit sidebar."""
import hashlib
import os
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from plant_expert.diagnosis import bayes, vision
from plant_expert.data.kg import likelihood_matrix, load_kg
from plant_expert.advice.retrieval import VectorIndex


@st.cache_resource
def load_resources(root, artifacts_dir):
    model, cfg = vision.load(artifacts_dir)
    kg = load_kg(root / "kg/kg.json")
    index_path = root / "kg/index.npz"
    index = VectorIndex.load(index_path) if index_path.exists() else None
    return model, cfg, kg, None, index


def diagnosis_context(root: Path):
    artifacts_dir = Path(os.environ.get("PLANT_ARTIFACTS", root / "artifacts"))
    if not all((artifacts_dir / name).is_file() for name in ("model.pt", "config.json")):
        st.error(f"Thiếu model.pt hoặc config.json trong {artifacts_dir}. Xem README để huấn luyện hoặc tạo checkpoint demo.")
        return None, None, None, None

    model, cfg, kg, graph, index = load_resources(root, artifacts_dir)
    classes = cfg["classes"]
    tau = float(cfg["tau"])
    _, likelihoods = likelihood_matrix(kg, classes)
    symptoms = kg["context_symptoms"]
    diseases = {d["id"]: d["name_vi"] for d in kg["diseases"]}

    if cfg.get("bootstrap"):
        st.warning("Checkpoint demo chưa được huấn luyện. Kết quả chỉ dùng để thử luồng ứng dụng.")

    st.header("Chẩn đoán cây cà chua")
    upload = st.file_uploader("Tải ảnh lá cà chua", type=["jpg", "jpeg", "png"])
    samples = sorted((root / "samples").glob("*.png"))
    sample = st.selectbox("Hoặc chọn ảnh mẫu", samples, index=None, format_func=lambda p: p.name) if upload is None else None
    image_input = upload if upload is not None else sample
    if image_input is None:
        return None, None, None, None

    image_key = image_input if isinstance(image_input, Path) else hashlib.sha256(image_input.getvalue()).hexdigest()
    if st.session_state.get("image_key") != image_key:
        try:
            with Image.open(image_input) as source:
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
