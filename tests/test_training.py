import json

import numpy as np
import torch
from PIL import Image
from torch import nn

from plant_expert.training import pipeline as training


def test_training_repeats_metrics_and_exports_serving_checkpoint(tmp_path, monkeypatch):
    images = []
    for index, label in enumerate(training.CLASSES):
        path = tmp_path / f"{index}.png"
        Image.new("RGB", (16, 16), (index * 20, 80, 120)).save(path)
        images.append((str(path), label))

    field_images = []
    for split in ("train", "test"):
        for index, (source, label) in enumerate(images):
            path = tmp_path / "plantdoc" / split / label / f"{index}.png"
            path.parent.mkdir(parents=True)
            with open(source, "rb") as file:
                path.write_bytes(file.read())
            field_images.append((str(path), label))
    monkeypatch.setattr(training, "load_splits", lambda *args, **kwargs: (images, images, images, field_images))
    monkeypatch.setattr(training, "build_model", lambda classes, **kwargs: nn.Sequential(
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(3, classes)
    ))
    monkeypatch.setattr(torch, "set_num_threads", lambda _: None)
    monkeypatch.setattr(torch, "use_deterministic_algorithms", lambda _: None)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)

    first = tmp_path / "first"
    second = tmp_path / "second"
    metrics = training.run_training(tmp_path, first, first / "metrics.json", smoke=True)
    repeated = training.run_training(tmp_path, second, second / "metrics.json", smoke=True)
    assert metrics == repeated == json.loads((first / "metrics.json").read_text())
    assert np.isfinite(metrics["entropy_threshold"])
    assert metrics["plantdoc_val_n"] == metrics["plantdoc_test_n"] == len(images)

    config = json.loads((first / "config.json").read_text())
    assert config["architecture"] == training.ARCHITECTURE
    assert config["classes"] == training.CLASSES
    model = training.build_model(len(config["classes"]))
    model.load_state_dict(torch.load(first / "model.pt", weights_only=True))
    for name, tensor in torch.load(second / "model.pt", weights_only=True).items():
        torch.testing.assert_close(model.state_dict()[name], tensor, rtol=0, atol=0)


def test_entropy_threshold_requires_both_validation_domains_to_be_reliable():
    probabilities = np.repeat([[0.99, 0.01]], 40, axis=0)
    domains = np.repeat([0, 1], 20)
    labels = np.repeat([0, 1], 20)
    assert training.calibrate_entropy(probabilities, labels, domains=domains) == -1
    assert training.calibrate_entropy(probabilities, np.zeros(40), domains=domains) > 0
