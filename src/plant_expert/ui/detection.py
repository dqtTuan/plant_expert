"""Crop detection from a local YOLO11 checkpoint."""

import html
import json
from pathlib import Path
from threading import Lock

import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from plant_expert.ui.theme import render_panel_header


CROP_NAMES = {
    "apple": "Táo",
    "blueberry": "Việt quất",
    "cherry_including_sour": "Anh đào",
    "corn_maize": "Ngô (bắp)",
    "grape": "Nho",
    "groundnut": "Lạc (đậu phộng)",
    "okra": "Đậu bắp",
    "orange": "Cam",
    "peach": "Đào",
    "pepper_bell": "Ớt chuông",
    "potato": "Khoai tây",
    "radish": "Củ cải",
    "raspberry": "Mâm xôi",
    "soybean": "Đậu tương",
    "squash": "Bí",
    "strawberry": "Dâu tây",
    "tomato": "Cà chua",
}

CONDITION_NAMES = {
    "leaf": "Phát hiện lá",
    "healthy": "Lá khỏe",
    "apple_scab": "Ghẻ táo",
    "bacterial_spot": "Đốm vi khuẩn",
    "black_leaf_spot": "Đốm đen lá",
    "black_rot": "Thối đen",
    "cedar_apple_rust": "Gỉ sắt tuyết tùng–táo",
    "cercospora_leaf_spot_gray_leaf_spot": "Đốm lá xám Cercospora",
    "common_rust": "Gỉ sắt thường",
    "downy_mildew": "Sương mai",
    "early_blight": "Đốm vòng sớm",
    "early_leaf_spot": "Đốm lá sớm",
    "esca_black_measles": "Esca",
    "flea_beetle": "Dấu hiệu bọ nhảy",
    "haunglongbing_citrus_greening": "Vàng lá gân xanh (HLB)",
    "insects_eaten_leaf": "Lá bị côn trùng ăn",
    "late_blight": "Mốc sương",
    "late_leaf_spot": "Đốm lá muộn",
    "leaf_blight_isariopsis_leaf_spot": "Cháy lá Isariopsis",
    "leaf_mold": "Mốc lá",
    "leaf_scorch": "Cháy lá",
    "leaf_spot": "Đốm lá",
    "mosaic": "Khảm lá",
    "mosaic_virus": "Khảm lá",
    "northern_leaf_blight": "Cháy lá phương Bắc",
    "powdery_mildew": "Phấn trắng",
    "rust": "Gỉ sắt",
    "septoria_leaf_spot": "Đốm lá Septoria",
    "spider_mites": "Nhện đỏ hai chấm",
    "target_spot": "Đốm vòng Target Spot",
    "yellow_leaf_curl_virus": "Xoăn vàng lá",
    "yellow_vein_mosaic_virus": "Khảm vàng gân lá",
}


def _display_label(label):
    key = label.lower().replace(" ", "_")
    for crop, name in CROP_NAMES.items():
        prefix = crop + "_"
        if key.startswith(prefix):
            condition = key[len(prefix):]
            return name, CONDITION_NAMES.get(condition, condition.replace("_", " "))
    return "Chưa xác định", label.replace("_", " ")


def _caption_font(size):
    for name in ("segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


@st.cache_resource
def load_detector(directory: Path, checkpoint_modified: int, config_modified: int):
    from ultralytics import YOLO

    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config.get("task") != "detect" or config.get("architecture") != "yolo11n":
        raise ValueError("Cấu hình cần dùng YOLO11n ở chế độ phát hiện đối tượng.")
    model = YOLO(str(directory / "detector.pt"), task="detect")
    if model.task != "detect" or dict(model.names) != {int(i): name for i, name in config["classes"].items()}:
        raise ValueError("Nhãn của checkpoint và cấu hình không khớp.")
    return model, config, Lock()


def detect_image(model, config, image, *, expected_crop=None):
    model_image = image
    method = config.get("background_removal")
    if method:
        from plant_expert.data.image_background import BACKGROUND_METHOD, remove_leaf_background

        if method != BACKGROUND_METHOD:
            raise ValueError("Cấu hình tách nền của checkpoint chưa được hỗ trợ.")
        model_image, _ = remove_leaf_background(image)
    result = model.predict(model_image, imgsz=config["imgsz"], conf=config["confidence"],
                           iou=config["iou"], rect=False, verbose=False)[0]
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    width = max(2, round(min(image.size) / 220))
    font = _caption_font(max(12, round(min(image.size) / 30)))
    rows = []
    for box in result.boxes:
        crop, condition = _display_label(result.names[int(box.cls.item())])
        if expected_crop is not None and crop != expected_crop:
            continue
        confidence = float(box.conf.item())
        x0, y0, x1, y1 = map(int, box.xyxy[0].tolist())
        draw.rectangle((x0, y0, x1, y1), outline="#21df9a", width=width)
        caption = f"{crop} · {confidence:.0%}"
        caption_width = draw.textlength(caption, font=font)
        position = (max(2, min(x0 + 2, image.width - caption_width - 2)), y0 + 2)
        draw.rectangle(draw.textbbox(position, caption, font=font), fill="#123229")
        draw.text(position, caption, fill="white", font=font)
        rows.append({"Cây trồng": crop, "Tình trạng dự đoán": condition, "Độ tin cậy": f"{confidence:.1%}"})
    return overlay, rows


def _render_detection_summary(top: dict) -> None:
    is_healthy = top["Tình trạng dự đoán"] in {"Lá khỏe", "Phát hiện lá"}
    card_cls = "healthy" if is_healthy else "alert"
    st.markdown(
        f"""
        <div class="detect-summary">
            <div class="detect-card">
                <div class="detect-label">Cây trồng</div>
                <div class="detect-value">{html.escape(top['Cây trồng'])}</div>
            </div>
            <div class="detect-card {card_cls}">
                <div class="detect-label">Chẩn đoán chính</div>
                <div class="detect-value">{html.escape(top['Tình trạng dự đoán'])}</div>
            </div>
            <div class="detect-card">
                <div class="detect-label">Độ tin cậy</div>
                <div class="detect-value">{html.escape(top['Độ tin cậy'])}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_detection(directory: Path):
    checkpoint, configuration = (directory / name for name in ("detector.pt", "config.json"))
    render_panel_header(
        "Soi bệnh qua ảnh lá",
        "Mỗi khung đánh dấu một phiến lá hoặc lá chét nhìn thấy trong ảnh để hỗ trợ chẩn đoán.",
    )
    upload = st.file_uploader("Tải ảnh cây trồng", type=["jpg", "jpeg", "png"], key="crop_detection")
    if upload is None:
        st.session_state.pop("last_detection", None)
        st.markdown(
            """
            <div class="photo-guide">
                <div class="photo-guide-title">Lưu ý khi chụp ảnh lá</div>
                <ul>
                    <li>Chụp rõ vết đốm, mảng mốc hoặc phần lá biến màu ở cự ly gần.</li>
                    <li>Ưu tiên ánh sáng ban ngày, tránh ngược nắng hoặc bóng tay che lá.</li>
                    <li>Sau khi nhận diện, ngữ cảnh bệnh sẽ tự động gắn sang khung hỏi đáp bên cạnh.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return
    try:
        with Image.open(upload) as image:
            source = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        st.error("Không đọc được ảnh. Hãy chọn ảnh JPEG hoặc PNG hợp lệ.")
        return
    try:
        model, config, lock = load_detector(directory, checkpoint.stat().st_mtime_ns,
                                           configuration.stat().st_mtime_ns)
    except (OSError, ValueError) as exc:
        st.error(f"Không nạp được mô hình phát hiện. {exc}")
        return
    supported_crops = sorted({_display_label(label)[0] for label in config["classes"].values()} - {"Chưa xác định"})
    expected_crop = st.selectbox(
        "Loại cây trong ảnh",
        [None, *supported_crops],
        format_func=lambda crop: crop or "Tự nhận diện",
        key="detection_expected_crop",
        help="Nếu bạn biết tên cây, chọn để chỉ hiển thị các khung mà mô hình dự đoán thuộc cây đó.",
    )
    with st.spinner("Đang phân tích ảnh lá…"), lock:
        overlay, rows = detect_image(model, config, source, expected_crop=expected_crop)
    st.image(overlay, width="stretch")
    if rows:
        top = max(rows, key=lambda r: float(r["Độ tin cậy"].rstrip("%")))
        _render_detection_summary(top)
        st.dataframe(rows, hide_index=True, width="stretch")
        st.session_state["last_detection"] = {
            "crop": top["Cây trồng"],
            "condition": top["Tình trạng dự đoán"],
            "confidence": top["Độ tin cậy"],
            "rows": rows,
        }
    elif expected_crop is not None:
        st.session_state.pop("last_detection", None)
        st.info(f"Không có khung nào được dự đoán là {expected_crop} ở ngưỡng phát hiện hiện tại.")
    else:
        st.session_state.pop("last_detection", None)
        st.info("Không có đối tượng nào vượt ngưỡng phát hiện.")
