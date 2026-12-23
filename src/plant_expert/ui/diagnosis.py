"""Image diagnosis and symptom questionnaire."""
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from plant_expert.diagnosis import bayes, vision
from plant_expert.data.kg import build_graph, likelihood_matrix, load_kg
from plant_expert.advice.retrieval import VectorIndex


@dataclass
class Diagnosis:
    kg: dict
    local_graph: nx.MultiDiGraph
    use_neo4j: bool
    index: VectorIndex | None
    classes: list[str]
    names: dict[str, str]
    probabilities: np.ndarray
    dialogue: bayes.State
    entropy: float
    mutual_information: float
    threshold: float
    passes: int
    confirmed_id: str | None


@st.cache_resource
def load_resources(root, artifacts_dir):
    model, cfg = vision.load(artifacts_dir)
    kg = load_kg(root / "kg/kg.json")
    index_path = root / "kg/index.npz"
    index = VectorIndex.load(index_path) if index_path.exists() else None
    return model, cfg, kg, build_graph(kg), index


def render_diagnosis(root: Path) -> Diagnosis | None:
    artifacts_root = root / "artifacts"
    trained_dir = artifacts_root / "training"
    candidates = (trained_dir, artifacts_root, artifacts_root / "yolo11-smoke")
    default_dir = next(
        (directory for directory in candidates
         if all((directory / name).is_file() for name in ("model.pt", "config.json"))),
        trained_dir,
    )
    artifacts_dir = Path(os.environ.get("PLANT_ARTIFACTS", default_dir))
    if not all((artifacts_dir / name).is_file() for name in ("model.pt", "config.json")):
        st.error(f"Thiếu model.pt hoặc config.json trong {artifacts_dir}. Xem README để huấn luyện hoặc tạo checkpoint demo.")
        return None

    backend = os.getenv("PLANT_GRAPH_BACKEND", "local").strip().lower()
    if backend not in ("local", "neo4j"):
        st.error("PLANT_GRAPH_BACKEND cần có giá trị local hoặc neo4j.")
        return None

    try:
        model, cfg, kg, local_graph, index = load_resources(root, artifacts_dir)
    except vision.IncompatibleCheckpointError:
        st.error(
            f"Checkpoint trong {artifacts_dir} không dùng YOLO11n-cls. "
            "Hãy huấn luyện lại hoặc chọn thư mục checkpoint YOLO11 bằng PLANT_ARTIFACTS."
        )
        return None
    classes = cfg["classes"]
    tau = float(cfg["tau"])
    passes = cfg.get("T", 20)
    _, likelihoods = likelihood_matrix(kg, classes)
    symptoms = kg["context_symptoms"]
    diseases = {d["id"]: d["name_vi"] for d in kg["diseases"]}

    demo = cfg.get("bootstrap") or cfg.get("smoke")
    if cfg.get("bootstrap"):
        st.warning("Checkpoint demo chưa được huấn luyện. Kết quả chỉ dùng để thử luồng ứng dụng.")
    elif cfg.get("smoke"):
        st.warning("Checkpoint kiểm thử được huấn luyện trên tập nhỏ. Kết quả chỉ dùng để thử ứng dụng.")

    st.header("Chẩn đoán cây cà chua")
    upload = st.file_uploader("Tải ảnh lá cà chua", type=["jpg", "jpeg", "png"])
    samples = sorted((root / "samples").glob("*.png"))
    sample = st.selectbox(
        "Hoặc chọn ảnh mẫu", samples, index=None, format_func=lambda p: p.name
    ) if upload is None and samples else None
    image_input = upload if upload is not None else sample
    if image_input is None:
        st.session_state.pop("image_key", None)
        return None

    image_id = image_input if isinstance(image_input, Path) else hashlib.sha256(image_input.getvalue()).hexdigest()
    image_key = (artifacts_dir, image_id)
    if st.session_state.get("image_key") != image_key:
        try:
            with Image.open(image_input) as source:
                image = source.convert("RGB")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            st.error("Không đọc được ảnh. Hãy chọn ảnh JPEG hoặc PNG hợp lệ.")
            return None
        with st.spinner(f"Đang phân tích ảnh với {passes} lượt MC Dropout..."):
            diagnosis = vision.diagnose(model, cfg, image)
        st.session_state.update(image_key=image_key, image=image, diagnosis=diagnosis)
        st.session_state.dialogue = bayes.start(diagnosis["p_mean"], diagnosis["H"], tau)
        st.session_state.pop("dashboard_graph", None)

    st.image(st.session_state.image, width=360)
    diagnosis = st.session_state.diagnosis

    dialogue = st.session_state.dialogue
    if dialogue.gated:
        st.subheader("Triệu chứng")
        if st.button("Đặt lại hỏi đáp"):
            st.session_state.dialogue = bayes.start(diagnosis["p_mean"], diagnosis["H"], tau)
            st.session_state.pop("dashboard_graph", None)
            st.rerun()

    labels = {"yes": "Có", "no": "Không", "unknown": "Không rõ"}
    for symptom, answer_code, _ in dialogue.history:
        st.write(f"{symptoms[symptom]['question_vi']} — {labels[answer_code]}")

    question = bayes.next_question(dialogue, likelihoods)
    confirmed_id = None
    if question is not None:
        gain = bayes.info_gain(dialogue.post, likelihoods[question, dialogue.cand])
        st.write(symptoms[question]["question_vi"])
        st.caption(f"Information Gain {gain:.3f}. Xác suất triệu chứng là ước lượng chuyên gia.")
        for column, (code, label) in zip(st.columns(3), labels.items()):
            if column.button(label, key=f"{image_key}_{question}_{code}"):
                st.session_state.dialogue = bayes.answer(dialogue, question, code, likelihoods)
                st.rerun()
    else:
        class_idx, probability, confirmed = bayes.final(dialogue)
        disease_id = classes[class_idx]
        result = f"{diseases[disease_id]} ({probability:.1%})"
        if confirmed and not demo:
            confirmed_id = disease_id
            st.success(f"Kết quả chẩn đoán: {result}")
        elif demo:
            st.info(f"Kết quả chạy thử: {result}")
        else:
            st.warning(f"Chưa đủ bằng chứng. Ứng viên có xác suất cao nhất: {result}")

    return Diagnosis(
        kg, local_graph, backend == "neo4j", index, classes, diseases, diagnosis["p_mean"], dialogue, diagnosis["H"],
        diagnosis["MI"], tau, passes, confirmed_id,
    )
