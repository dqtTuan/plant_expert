from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from plant_expert.ui.detection import detect_image


@pytest.mark.parametrize(
    ("expected_crop", "expected_names"),
    [(None, ["Lạc (đậu phộng)", "Đậu bắp"]), ("Đậu bắp", ["Đậu bắp"]), ("Cà chua", [])],
)
def test_expected_crop_filters_detections_without_relabeling(expected_crop, expected_names):
    boxes = [
        SimpleNamespace(cls=torch.tensor(0), conf=torch.tensor(.91), xyxy=torch.tensor([[6, 6, 48, 62]])),
        SimpleNamespace(cls=torch.tensor(1), conf=torch.tensor(.83), xyxy=torch.tensor([[62, 9, 109, 63]])),
    ]
    model = SimpleNamespace(predict=lambda *_, **__: [
        SimpleNamespace(names={0: "groundnut_leaf", 1: "okra_leaf_spot"}, boxes=boxes)
    ])
    image = Image.new("RGB", (120, 80))
    config = {"imgsz": 192, "confidence": .25, "iou": .7}

    _, rows = detect_image(model, config, image, expected_crop=expected_crop)

    assert [row["Cây trồng"] for row in rows] == expected_names
    if expected_crop == "Đậu bắp":
        assert rows == [{"Cây trồng": "Đậu bắp", "Tình trạng dự đoán": "Đốm lá", "Độ tin cậy": "83.0%"}]
