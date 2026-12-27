"""Detect crop leaves and optionally classify each detected region."""

import html
import json
import re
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
    "gray_leaf_spot": "Đốm lá xám",
    "haunglongbing_citrus_greening": "Vàng lá gân xanh (HLB)",
    "insects_eaten_leaf": "Lá bị côn trùng ăn",
    "late_blight": "Mốc sương",
    "late_leaf_spot": "Đốm lá muộn",
    "leaf_blight_isariopsis_leaf_spot": "Cháy lá Isariopsis",
    "leaf_blight": "Cháy lá",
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
    "yellow_virus": "Virus vàng lá",
}

GENERIC_LEAF_LABELS = {"leaf", "leaves", "plant_leaf", "plant_leaves"}
NON_DISEASE_CONDITIONS = {CONDITION_NAMES["healthy"], CONDITION_NAMES["leaf"]}
MIN_CROP_CONFIDENCE = 0.30
CROP_ALIASES = {
    "bell_pepper": "pepper_bell", "cherry": "cherry_including_sour",
    "corn": "corn_maize", "soyabean": "soybean",
}
CONDITION_ALIASES = {"scab": "apple_scab", "mold": "leaf_mold", "two_spotted_spider_mites": "spider_mites"}


def _display_label(label):
    if "___" in label:
        return _display_classifier_label(label)
    key = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    for alias, crop in CROP_ALIASES.items():
        if (key == alias or key.startswith(alias + "_")) and not key.startswith(crop + "_"):
            key = crop + key[len(alias):]
            break
    if key in GENERIC_LEAF_LABELS:
        return "Chưa xác định", CONDITION_NAMES["leaf"]
    if key in CROP_NAMES:
        return CROP_NAMES[key], CONDITION_NAMES["leaf"]
    for crop, name in CROP_NAMES.items():
        prefix = crop + "_"
        if key.startswith(prefix):
            condition = key[len(prefix):]
            if condition not in CONDITION_NAMES:
                condition = condition.removesuffix("_leaf")
            if condition not in CONDITION_NAMES:
                condition = condition.removeprefix("leaf_")
                condition = CONDITION_ALIASES.get(condition, condition)
            return name, CONDITION_NAMES.get(condition, condition.replace("_", " "))
    return "Chưa xác định", label.replace("_", " ")


def _display_classifier_label(label):
    crop, _, condition = label.partition("___")
    crop = re.sub(r"[^a-z0-9]+", "_", crop.lower()).strip("_")
    condition = re.sub(r"[^a-z0-9]+", "_", condition.lower()).strip("_")
    if crop == "tomato":
        condition = condition.removeprefix("tomato_")
    if condition == "spider_mites_two_spotted_spider_mite":
        condition = "spider_mites"
    return _display_label(f"{crop}_{condition}")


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


@st.cache_resource
def load_yolo26_detector(checkpoint: Path, checkpoint_modified: int):
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    architecture = Path(getattr(model.model, "yaml", {}).get("yaml_file") or "").stem
    if model.task != "detect" or not re.fullmatch(r"yolo26[nslmx]", architecture):
        raise ValueError("best.pt cần là checkpoint YOLO26 Detect.")
    has_leaf_labels = any(
        re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") in GENERIC_LEAF_LABELS
        or (_display_label(name)[0] != "Chưa xác định" and re.search(r"[_ -]", name))
        for name in model.names.values()
    )
    if not has_leaf_labels:
        raise ValueError("Checkpoint không có nhãn lá hoặc bệnh cây. Hãy dùng best.pt đã train với dataset detection.")
    config = {
        "architecture": architecture,
        "classes": model.names,
        "imgsz": model.overrides.get("imgsz") or 640,
        "confidence": 0.15,
        "iou": 0.70,
    }
    return model, config, Lock()


def find_yolo26_checkpoint(directory: Path) -> Path | None:
    for path in (directory / "weights/best.pt", directory / "best.pt"):
        if path.is_file():
            return path
    return None


@st.cache_resource
def load_classifier(checkpoint: Path, checkpoint_modified: int):
    from ultralytics import YOLO

    model = YOLO(str(checkpoint))
    if model.task != "classify":
        raise ValueError("Checkpoint phân loại cần dùng mô hình YOLO Classification.")
    return model, Lock()


def detect_image(model, config, image, *, classifier, expected_crop=None):
    model_image = image
    method = config.get("background_removal")
    if method:
        from plant_expert.data.image_background import BACKGROUND_METHOD, remove_leaf_background

        if method != BACKGROUND_METHOD:
            raise ValueError("Cấu hình tách nền của checkpoint chưa được hỗ trợ.")
        model_image, _ = remove_leaf_background(image)
    result = model.predict(model_image, imgsz=config["imgsz"], conf=config["confidence"],
                           iou=config["iou"], rect=False, verbose=False)[0]
    regions = []
    for box in result.boxes:
        x0, y0, x1, y1 = map(int, box.xyxy[0].tolist())
        bounds = (max(0, x0), max(0, y0), min(image.width, x1), min(image.height, y1))
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            continue
        regions.append((bounds, float(box.conf.item())))
    if not any(score >= MIN_CROP_CONFIDENCE for _, score in regions):
        regions = [(None, None)]

    labels = {i: _display_classifier_label(label) for i, label in classifier.names.items()}
    classified = []
    for start in range(0, len(regions), 16):
        batch = regions[start:start + 16]
        crops = [image if bounds is None else image.crop(bounds) for bounds, _ in batch]
        predictions = classifier.predict(crops, imgsz=224, verbose=False)
        for (bounds, box_confidence), prediction in zip(batch, predictions, strict=True):
            crop, condition = labels[prediction.probs.top1]
            if expected_crop is not None and crop != expected_crop:
                continue
            confidence = float(prediction.probs.top1conf.item())
            classified.append((bounds, box_confidence, crop, condition, confidence))

    classified.sort(key=lambda leaf: (leaf[3] not in NON_DISEASE_CONDITIONS, leaf[4]), reverse=True)
    overlay = image.copy()
    draw = ImageDraw.Draw(overlay)
    width = max(2, round(min(image.size) / 220))
    font = _caption_font(max(12, round(min(image.size) / 30)))
    rows = []
    for bounds, box_confidence, crop, condition, confidence in classified:
        if bounds is not None:
            x0, y0, _, _ = bounds
            draw.rectangle(bounds, outline="#21df9a", width=width)
            caption = f"{crop} · {condition} · {confidence:.0%}"
            caption_width = draw.textlength(caption, font=font)
            position = (max(2, min(x0 + 2, image.width - caption_width - 2)), y0 + 2)
            draw.rectangle(draw.textbbox(position, caption, font=font), fill="#123229")
            draw.text(position, caption, fill="white", font=font)
        rows.append({
            "Cây trồng": crop, "Tình trạng dự đoán": condition,
            "Độ tin cậy": f"{confidence:.1%}",
            "Điểm khung": f"{box_confidence:.1%}" if box_confidence is not None else "—",
        })
    return overlay, rows


def _render_detection_summary(top: dict) -> None:
    is_healthy = top["Tình trạng dự đoán"] in NON_DISEASE_CONDITIONS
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


def render_detection(directory: Path, *, classifier_path: Path):
    checkpoint, configuration = (directory / name for name in ("detector.pt", "config.json"))
    yolo26_checkpoint = find_yolo26_checkpoint(directory)
    render_panel_header(
        "Soi bệnh qua ảnh lá",
        "Mỗi khung đánh dấu một phiến lá hoặc lá chét nhìn thấy trong ảnh để hỗ trợ chẩn đoán.",
    )
    upload = st.file_uploader("Tải ảnh cây trồng", type=["jpg", "jpeg", "png"], key="crop_detection")
    st.session_state.pop("last_detection", None)
    if upload is None:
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
        if yolo26_checkpoint is not None:
            model, config, lock = load_yolo26_detector(yolo26_checkpoint, yolo26_checkpoint.stat().st_mtime_ns)
        else:
            model, config, lock = load_detector(directory, checkpoint.stat().st_mtime_ns,
                                               configuration.stat().st_mtime_ns)
    except (OSError, ValueError) as exc:
        st.error(f"Không nạp được mô hình phát hiện. {exc}")
        return
    try:
        classifier, classifier_lock = load_classifier(classifier_path, classifier_path.stat().st_mtime_ns)
    except (OSError, ValueError, RuntimeError) as exc:
        st.error(f"Không nạp được mô hình phân loại. {exc}")
        return
    crops = {_display_classifier_label(label)[0] for label in classifier.names.values()}
    expected_crop = st.selectbox(
        "Loại cây trong ảnh",
        [None, *sorted(crops - {"Chưa xác định"})],
        format_func=lambda crop: crop or "Tự nhận diện",
        key="detection_expected_crop",
        help="Lọc kết quả theo loại cây do mô hình phân loại dự đoán.",
    )
    try:
        with st.spinner("Đang phân tích ảnh lá…"), lock, classifier_lock:
            overlay, rows = detect_image(
                model, config, source, expected_crop=expected_crop, classifier=classifier,
            )
    except (ValueError, OSError, RuntimeError) as exc:
        st.error(f"Không phân tích được ảnh lá. {exc}")
        return
    st.image(overlay, width="stretch")
    if rows:
        top = rows[0]
        _render_detection_summary(top)
        st.dataframe(rows, hide_index=True, width="stretch")
        st.session_state["last_detection"] = {
            "crop": top["Cây trồng"],
            "condition": top["Tình trạng dự đoán"],
            "confidence": top["Độ tin cậy"],
            "rows": rows,
        }
    elif expected_crop is not None:
        st.info(f"Không có kết quả phân loại nào khớp với {expected_crop}.")
