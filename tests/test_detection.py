from types import SimpleNamespace

import pytest
import torch
from PIL import Image, ImageDraw

from plant_expert.ui.detection import detect_image, load_yolo26_detector


@pytest.mark.parametrize(
    ("expected_crop", "expected_names"),
    [(None, ["Cà chua", "Ngô (bắp)"]), ("Ngô (bắp)", ["Ngô (bắp)"]), ("Táo", [])],
)
def test_expected_crop_filters_classifier_labels(expected_crop, expected_names):
    boxes = [
        SimpleNamespace(conf=torch.tensor(.91), xyxy=torch.tensor([[6, 6, 48, 62]])),
        SimpleNamespace(conf=torch.tensor(.83), xyxy=torch.tensor([[62, 9, 109, 63]])),
    ]
    model = SimpleNamespace(predict=lambda *_, **__: [SimpleNamespace(boxes=boxes)])

    def classify(crops, **_):
        assert [crop.size for crop in crops] == [(42, 56), (47, 54)]
        return [SimpleNamespace(probs=SimpleNamespace(top1=i, top1conf=torch.tensor(.95))) for i in (0, 1)]

    classifier = SimpleNamespace(names={0: "Tomato___healthy", 1: "Corn_(maize)___healthy"}, predict=classify)
    image = Image.new("RGB", (120, 80))
    config = {"imgsz": 640, "confidence": .25, "iou": .7}

    _, rows = detect_image(model, config, image, expected_crop=expected_crop, classifier=classifier)

    assert [row["Cây trồng"] for row in rows] == expected_names
    if expected_crop == "Ngô (bắp)":
        assert rows[0]["Điểm khung"] == "83.0%"
        assert rows[0]["Độ tin cậy"] == "95.0%"


def test_classifier_receives_all_valid_leaf_crops():
    boxes = [
        SimpleNamespace(cls=torch.tensor(0), conf=torch.tensor(.91), xyxy=torch.tensor([[-4, 3, 32, 41]])),
        SimpleNamespace(cls=torch.tensor(1), conf=torch.tensor(.83), xyxy=torch.tensor([[40, 3, 65, 41]])),
    ]
    model = SimpleNamespace(predict=lambda *_, **__: [
        SimpleNamespace(names={0: "tomato_healthy", 1: "okra_leaf_spot"}, boxes=boxes)
    ])

    def classify(crops, **options):
        assert [crop.size for crop in crops] == [(32, 38), (25, 38)]
        assert options["imgsz"] == 224
        return [SimpleNamespace(probs=SimpleNamespace(top1=i, top1conf=torch.tensor(.96))) for i in (0, 1)]

    classifier = SimpleNamespace(
        names={0: "Tomato___Tomato_Yellow_Leaf_Curl_Virus", 1: "Apple___Apple_scab"}, predict=classify,
    )
    image = Image.new("RGB", (70, 50))
    config = {"imgsz": 192, "confidence": .25, "iou": .7}

    _, rows = detect_image(model, config, image, classifier=classifier)

    assert [row["Tình trạng dự đoán"] for row in rows] == ["Xoăn vàng lá", "Ghẻ táo"]
    assert rows[0]["Điểm khung"] == "91.0%"
    assert rows[0]["Độ tin cậy"] == "96.0%"


@pytest.mark.parametrize("box_scores", [(), (.22, .29)])
def test_classifier_uses_full_image_when_no_box_is_reliable(box_scores):
    image = Image.new("RGB", (80, 60), "green")
    boxes = [
        SimpleNamespace(conf=torch.tensor(score), xyxy=torch.tensor([[5, 5, 25, 25]]))
        for score in box_scores
    ]
    model = SimpleNamespace(predict=lambda *_, **__: [SimpleNamespace(boxes=boxes)])

    def classify(images, **_):
        assert len(images) == 1 and images[0] is image
        return [SimpleNamespace(probs=SimpleNamespace(top1=0, top1conf=torch.tensor(.92)))]

    classifier = SimpleNamespace(names={0: "Apple___Apple_scab"}, predict=classify)
    config = {"imgsz": 640, "confidence": .15, "iou": .7}

    overlay, rows = detect_image(model, config, image, classifier=classifier)

    assert overlay.tobytes() == image.tobytes()
    assert rows == [{
        "Cây trồng": "Táo", "Tình trạng dự đoán": "Ghẻ táo",
        "Độ tin cậy": "92.0%", "Điểm khung": "—",
    }]


def test_disease_predictions_are_ranked_before_healthy_leaves():
    boxes = [
        SimpleNamespace(conf=torch.tensor(.9), xyxy=torch.tensor([[x, 5, x + 25, 35]]))
        for x in (0, 30, 60)
    ]
    model = SimpleNamespace(predict=lambda *_, **__: [SimpleNamespace(boxes=boxes)])
    classifier = SimpleNamespace(
        names={0: "Apple___healthy", 1: "Apple___Apple_scab", 2: "Apple___Black_rot"},
        predict=lambda *_, **__: [
            SimpleNamespace(probs=SimpleNamespace(top1=i, top1conf=torch.tensor(score)))
            for i, score in enumerate((.99, .7, .8))
        ],
    )

    _, rows = detect_image(
        model, {"imgsz": 640, "confidence": .25, "iou": .7}, Image.new("RGB", (90, 45)),
        classifier=classifier,
    )

    assert [row["Tình trạng dự đoán"] for row in rows] == ["Thối đen", "Ghẻ táo", "Lá khỏe"]
    assert [row["Độ tin cậy"] for row in rows] == ["80.0%", "70.0%", "99.0%"]


def test_classifier_keeps_crop_prefix_when_part_of_disease_name():
    from plant_expert.ui.detection import _display_classifier_label

    assert _display_classifier_label("Apple___Apple_scab") == ("Táo", "Ghẻ táo")


def test_classifier_receives_original_leaf_crop():
    image = Image.new("RGB", (60, 60), (8, 8, 8))
    draw = ImageDraw.Draw(image)
    draw.rectangle((18, 18, 41, 41), fill=(25, 120, 30))
    draw.rectangle((27, 27, 32, 32), fill=(98, 40, 20))
    box = SimpleNamespace(cls=torch.tensor(0), conf=torch.tensor(.9), xyxy=torch.tensor([[10, 10, 50, 50]]))

    def detect(source, **_):
        assert source is image
        assert source.getpixel((10, 10)) == (8, 8, 8)
        return [SimpleNamespace(names={0: "apple_leaf"}, boxes=[box])]

    def classify(crops, **_):
        leaf, = crops
        assert leaf.getpixel((0, 0)) == (8, 8, 8)
        assert leaf.getpixel((10, 10)) == (25, 120, 30)
        assert leaf.getpixel((19, 19)) == (98, 40, 20)
        return [SimpleNamespace(probs=SimpleNamespace(top1=0, top1conf=torch.tensor(.97)))]

    _, rows = detect_image(
        SimpleNamespace(predict=detect), {"imgsz": 640, "confidence": .25, "iou": .7}, image,
        classifier=SimpleNamespace(names={0: "Apple___Apple_scab"}, predict=classify),
    )
    assert rows[0]["Tình trạng dự đoán"] == "Ghẻ táo"
    assert "Tách nền" not in rows[0]


@pytest.mark.parametrize(("label", "expected"), [
    ("Apple Scab Leaf", ("Táo", "Ghẻ táo")),
    ("Bell_pepper leaf spot", ("Ớt chuông", "Đốm lá")),
    ("Cherry leaf", ("Anh đào", "Phát hiện lá")),
    ("Soyabean leaf", ("Đậu tương", "Phát hiện lá")),
    ("corn_maize_common_rust", ("Ngô (bắp)", "Gỉ sắt thường")),
])
def test_detector_label_formats(label, expected):
    from plant_expert.ui.detection import _display_label

    assert _display_label(label) == expected


@pytest.mark.parametrize("names", [{0: "leaf"}, {0: "person", 1: "apple", 2: "potted plant"}])
def test_yolo26_checkpoint_requires_leaf_labels(names, tmp_path, monkeypatch):
    model = SimpleNamespace(
        task="detect", model=SimpleNamespace(yaml={"yaml_file": "yolo26s.yaml"}),
        names=names, overrides={"imgsz": 512},
    )
    monkeypatch.setattr("ultralytics.YOLO", lambda _: model)
    checkpoint = tmp_path / "best.pt"
    if names[0] != "leaf":
        with pytest.raises(ValueError, match="không có nhãn lá"):
            load_yolo26_detector(checkpoint, 1)
        return

    _, config, _ = load_yolo26_detector(checkpoint, 1)
    model.predict = lambda *_, **__: [SimpleNamespace(names=names, boxes=[
        SimpleNamespace(cls=torch.tensor(0), conf=torch.tensor(.82), xyxy=torch.tensor([[0, 0, 20, 20]])),
    ])]
    classifier = SimpleNamespace(names={0: "Apple___Apple_scab"}, predict=lambda *_, **__: [
        SimpleNamespace(probs=SimpleNamespace(top1=0, top1conf=torch.tensor(.95))),
    ])

    _, rows = detect_image(model, config, Image.new("RGB", (48, 48)), classifier=classifier)

    assert config["imgsz"] == 512
    assert config["confidence"] == .15
    assert rows[0]["Tình trạng dự đoán"] == "Ghẻ táo"
    assert rows[0]["Độ tin cậy"] == "95.0%"
