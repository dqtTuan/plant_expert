"""Unified Streamlit entry point connecting YOLO detection, Tomato KG, 17-PDF Semantic RAG, and Neo4j."""
import os
from pathlib import Path
from uuid import uuid4

import streamlit as st

from plant_expert.data.doc_config import load_doc_settings
from plant_expert.ui.chat import render_chat
from plant_expert.ui.detection import find_yolo26_checkpoint, render_detection
from plant_expert.ui.theme import (
    inject_farmer_theme,
    render_hero_banner,
    render_panel_header,
    render_sidebar_brand,
    render_status_cards,
)

ROOT = Path(__file__).resolve().parent
settings = load_doc_settings(ROOT / ".env")

CROPS = [
    "Tự động", "Cà chua", "Khoai tây", "Cam", "Bí đỏ", "Nho",
    "Ngô", "Ớt chuông", "Đào", "Anh đào", "Dâu tây", "Táo",
]

st.set_page_config(
    page_title="Trợ lý cây trồng",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_farmer_theme()

yolo26_dir = ROOT / "artifacts/model/plant_yolo26s"
default_detector_dir = yolo26_dir if find_yolo26_checkpoint(yolo26_dir) else ROOT / "artifacts/detection-kaggle"
detector_dir = Path(os.environ.get("PLANT_DETECTION_ARTIFACTS", default_detector_dir))
classifier_path = Path(os.environ.get("PLANT_CLASSIFIER_CHECKPOINT", ROOT / "artifacts/model/export/classifier.pt"))
chat_path = Path(os.environ.get("PLANT_CHAT_DB", ROOT / "data/chat_history.sqlite3"))
has_detector = find_yolo26_checkpoint(detector_dir) is not None or all(
    (detector_dir / name).is_file() for name in ("detector.pt", "config.json")
)
has_classifier = classifier_path.is_file()
has_image_pipeline = has_detector and has_classifier
has_doc_rag = settings.vectors_path.exists() or settings.neo4j_configured
default_use_rag = os.getenv("PLANT_USE_DOC_RAG", "1").strip() != "0" and has_doc_rag

with st.sidebar:
    render_sidebar_brand()

    st.markdown('<div class="sidebar-section-label">Nguồn tri thức</div>', unsafe_allow_html=True)
    render_status_cards(
        [
            ("YOLO nhận diện lá", has_image_pipeline, "Sẵn sàng", "Chưa đủ model"),
            ("17 PDF Kỹ thuật", settings.vectors_path.exists(), "Sẵn sàng", "Chưa lập chỉ mục"),
            ("Tomato KG (TT 25/2024)", (ROOT / "kg/kg.json").exists(), "Sẵn sàng", "Thiếu dữ liệu"),
            ("Neo4j AuraDB", settings.neo4j_configured, "Đã kết nối", "Chạy cục bộ"),
        ]
    )

    st.markdown('<div class="sidebar-section-label">Tùy chỉnh tư vấn</div>', unsafe_allow_html=True)
    use_doc_rag = st.checkbox("Bật GraphRAG (PDF + Đồ thị Tri thức)", value=default_use_rag)
    rag_mode = st.radio(
        "Chế độ truy xuất",
        ["hybrid", "vector"],
        index=0,
        format_func=lambda m: "Hybrid (Vector + Đồ thị)" if m == "hybrid" else "Chỉ Vector",
        disabled=not use_doc_rag,
    )
    crop_choice = st.selectbox("Lọc theo cây trồng", CROPS, index=0, disabled=not use_doc_rag)
    top_k = st.slider("Số đoạn tài liệu PDF truy xuất", min_value=2, max_value=10, value=5, disabled=not use_doc_rag)

    st.divider()
    if st.button("Bắt đầu cuộc trò chuyện mới", width="stretch"):
        st.query_params["chat"] = uuid4().hex
        st.rerun()

    st.markdown(
        """
        <div class="farmer-tip-box" style="margin-top: 0.85rem;">
            <strong>Hướng dẫn nhanh</strong><br>
            1. Chụp rõ mặt lá có đốm, vàng hoặc xoăn dưới ánh sáng tự nhiên.<br>
            2. Tải ảnh lên để hệ thống khoanh vùng và nhận diện sơ bộ.<br>
            3. Đặt câu hỏi về biện pháp phòng trừ, hoạt chất và thời gian cách ly.
        </div>
        """,
        unsafe_allow_html=True,
    )

render_hero_banner(
    has_detector=has_image_pipeline,
    use_doc_rag=use_doc_rag,
    crop_choice=crop_choice,
)

left_col, right_col = st.columns([4.2, 7.8], gap="large")

with left_col:
    with st.container(border=True):
        if has_image_pipeline:
            render_detection(detector_dir, classifier_path=classifier_path)
        else:
            st.session_state.pop("last_detection", None)
            render_panel_header(
                "Soi bệnh qua ảnh lá",
                "Tải ảnh lá cây trồng để nhận diện loại cây và dấu hiệu bệnh hại.",
            )
            if not has_detector:
                st.info(
                    f"Để bật phát hiện lá, đặt weights/best.pt đã huấn luyện hoặc cặp detector.pt và config.json trong {detector_dir}."
                )
            if not has_classifier:
                st.info(f"Đặt checkpoint phân loại lá tại {classifier_path}.")
            st.markdown(
                """
                <div class="photo-guide">
                    <div class="photo-guide-title">Tư vấn qua mô tả văn bản</div>
                    <ul>
                        <li>Bạn vẫn có thể mô tả triệu chứng lá, thân, quả ở khung hỏi đáp bên phải.</li>
                        <li>Nêu rõ tên cây trồng, vị trí vết bệnh (lá già, lá non, mặt dưới lá) và thời tiết gần đây.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

with right_col:
    with st.container(border=True):
        render_chat(
            chat_path,
            use_doc_rag=use_doc_rag,
            rag_mode=rag_mode,
            crop_filter=None if crop_choice == "Tự động" else crop_choice,
            top_k=top_k,
        )
