"""Train, calibrate, evaluate, and export the tomato leaf classifier."""
import json
import os
import random
from functools import partial
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from plant_expert.data.kg import CLASSES
from plant_expert.training.datasets import load_splits
from plant_expert.diagnosis.vision import build_model, mc_predict, predictive_entropy, preprocess


class LeafDataset(Dataset):
    def __init__(self, items, transform):
        self.items = items
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, CLASSES.index(label)


def calibrate_entropy(probabilities: np.ndarray, labels: np.ndarray) -> float:
    entropy = predictive_entropy(probabilities)
    order = np.argsort(entropy)
    errors = probabilities.argmax(axis=1) != labels
    risk = np.cumsum(errors[order]) / np.arange(1, len(labels) + 1)
    # Tied scores must be accepted together, matching the serving rule H <= tau.
    group_end = np.r_[np.diff(entropy[order]) > 0, True]
    accepted = np.flatnonzero((risk <= 0.05) & group_end)
    return float(entropy[order[accepted[-1]]] if len(accepted) else np.quantile(entropy, 0.8))


def evaluate_mc(model, loader, device: str, passes: int) -> tuple[np.ndarray, np.ndarray]:
    probabilities, labels = [], []
    for images, batch_labels in loader:
        probabilities.append(mc_predict(model, images.to(device), T=passes).mean(axis=0))
        labels.append(batch_labels.numpy())
    return np.concatenate(probabilities), np.concatenate(labels)


def run_training(
    data_dir: Path,
    output_dir: Path,
    metrics_path: Path,
    *,
    seed: int = 42,
    smoke: bool = False,
    device: str = "cpu",
    threads: int = 4,
    kaggle_input: Path | None = None,
) -> dict:
    """Fit on PlantVillage, calibrate on validation, and report both test sets."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

    train, val, test, plantdoc = load_splits(data_dir, seed=seed, smoke=smoke, kaggle_input=kaggle_input)
    cfg = dict(classes=CLASSES, p_drop=0.3, img_size=224, mean=[0.485, 0.456, 0.406],
               std=[0.229, 0.224, 0.225], T=20)
    train_transform = transforms.Compose([
        transforms.Resize((cfg["img_size"], cfg["img_size"])),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize(cfg["mean"], cfg["std"]),
    ])
    eval_transform = transforms.Lambda(lambda image: preprocess(image, cfg).squeeze(0))
    loader = partial(DataLoader, batch_size=32)
    train_loader = loader(LeafDataset(train, train_transform), shuffle=True,
                          generator=torch.Generator().manual_seed(seed))
    val_loader = loader(LeafDataset(val, eval_transform))

    model = build_model(len(CLASSES), p_drop=cfg["p_drop"], pretrained=not smoke).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    loss_function = nn.CrossEntropyLoss()
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "model.pt"
    epochs = 1 if smoke else 8
    best_accuracy = -1.0
    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad()
            loss = loss_function(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            correct = sum((model(images.to(device)).argmax(dim=-1).cpu() == labels).sum().item()
                          for images, labels in val_loader)
        accuracy = correct / len(val)
        print(f"Epoch {epoch + 1}/{epochs} - val_acc={accuracy:.4f}", flush=True)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), checkpoint)

    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    val_probabilities, val_labels = evaluate_mc(model, val_loader, device, cfg["T"])
    cfg["tau"] = calibrate_entropy(val_probabilities, val_labels)
    metrics = {"val_accuracy": best_accuracy, "entropy_threshold": cfg["tau"]}
    for name, items in (("plantvillage", test), ("plantdoc", plantdoc)):
        probabilities, labels = evaluate_mc(model, loader(LeafDataset(items, eval_transform)), device, cfg["T"])
        correct = probabilities.argmax(axis=1) == labels
        accepted = predictive_entropy(probabilities) <= cfg["tau"]
        metrics[f"{name}_accuracy"] = float(correct.mean())
        metrics[f"{name}_coverage"] = float(accepted.mean())
        if accepted.any():
            metrics[f"{name}_selective_risk"] = float(1 - correct[accepted].mean())

    (output_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics
