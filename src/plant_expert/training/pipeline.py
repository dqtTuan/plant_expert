"""Train, calibrate, evaluate, and export the tomato leaf classifier."""
import json
import os
import random
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.special import softmax
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from plant_expert.data.kg import CLASSES, likelihood_matrix, load_kg
from plant_expert.training import evaluation
from plant_expert.training.datasets import load_splits
from plant_expert.diagnosis.vision import build_model, predictive_entropy, preprocess

KG_PATH = Path(__file__).resolve().parents[3] / "kg/kg.json"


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


def calibrate_entropy(probabilities: np.ndarray, labels: np.ndarray,
                      domains: np.ndarray | None = None) -> float:
    entropy = predictive_entropy(probabilities)
    order = np.argsort(entropy)
    errors = (probabilities.argmax(axis=1) != labels)[order]
    domains = np.zeros(len(labels), dtype=int) if domains is None else domains[order]
    # Tied scores must be accepted together, matching the serving rule H <= tau.
    valid = np.r_[np.diff(entropy[order]) > 0, True]
    for domain in np.unique(domains):
        included = domains == domain
        counts = np.cumsum(included)
        mistakes = np.cumsum(errors & included)
        # Require enough accepted validation cases per domain to rule out a one-image cutoff.
        valid &= (counts >= min(20, included.sum())) & (mistakes <= 0.05 * counts)
    accepted = np.flatnonzero(valid)
    return float(entropy[order[accepted[-1]]]) if len(accepted) else -1.0


def model_config(*, smoke: bool, epochs: int, seed: int, device: str) -> dict:
    return dict(classes=CLASSES, p_drop=0.3, img_size=224, mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225], T=20, smoke=smoke, epochs=epochs, seed=seed,
                training_device=device, torch_version=str(torch.__version__),
                torchvision_version=version("torchvision"))


def run_training(
    data_dir: Path,
    output_dir: Path,
    metrics_path: Path,
    *,
    seed: int = 42,
    smoke: bool = False,
    device: str = "cpu",
    threads: int = 4,
    epochs: int = 8,
    kaggle_input: Path | None = None,
) -> dict:
    """Fit on PlantVillage, calibrate on validation, and report both test sets."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    epochs = 1 if smoke else epochs
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

    train, val, test, plantdoc = load_splits(data_dir, seed=seed, smoke=smoke, kaggle_input=kaggle_input)
    cfg = model_config(smoke=smoke, epochs=epochs, seed=seed, device=device)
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
    return evaluate_model(model, (val, test, plantdoc), cfg, output_dir, metrics_path, device=device)


def evaluate_model(model, splits, cfg, output_dir, metrics_path, *, device):
    """Calibrate a trained checkpoint and export comparisons for its held-out splits."""
    torch.manual_seed(cfg["seed"])
    val, test, plantdoc = splits
    field_val = [item for item in plantdoc if Path(item[0]).parent.parent.name == "train"]
    field_test = [item for item in plantdoc if Path(item[0]).parent.parent.name == "test"]
    if not field_test:
        raise ValueError("Thiếu tập test chính thức của PlantDoc để đánh giá độc lập.")
    loader = partial(DataLoader, batch_size=32)
    eval_transform = transforms.Lambda(lambda image: preprocess(image, cfg).squeeze(0))
    val_loader = loader(LeafDataset(val, eval_transform))
    val_logits, val_probabilities, _, val_labels = evaluation.predict(model, val_loader, device, cfg["T"])
    validation = {"PlantVillage": (val_probabilities, val_labels)}
    if field_val:
        field_loader = loader(LeafDataset(field_val, eval_transform))
        field_logits, field_probs, _, field_labels = evaluation.predict(model, field_loader, device, cfg["T"])
        validation["PlantDoc"] = (field_probs, field_labels)
        domains = np.repeat([0, 1], [len(val_labels), len(field_labels)])
        cfg["tau"] = calibrate_entropy(np.vstack((val_probabilities, field_probs)),
                                       np.r_[val_labels, field_labels], domains=domains)
        cfg["temperature"] = evaluation.fit_temperature(
            np.vstack((val_logits, field_logits)), np.r_[val_labels, field_labels]
        )
    else:
        cfg["tau"] = -1.0
        cfg["temperature"] = evaluation.fit_temperature(val_logits, val_labels)
    metrics = {"val_accuracy": float((val_logits.argmax(axis=1) == val_labels).mean()),
               "entropy_threshold": cfg["tau"], "temperature": cfg["temperature"],
               "smoke": cfg["smoke"], "epochs": cfg["epochs"],
               "plantdoc_val_n": len(field_val), "plantdoc_test_n": len(field_test)}
    for name, (probabilities, labels) in validation.items():
        accepted = predictive_entropy(probabilities) <= cfg["tau"]
        prefix = f"{name.lower()}_validation"
        metrics[f"{prefix}_coverage"] = float(accepted.mean())
        if accepted.any():
            errors = probabilities.argmax(axis=1) != labels
            metrics[f"{prefix}_selective_risk"] = float(errors[accepted].mean())
    comparisons, curves = [], []
    splits = [("plantvillage", test, None), ("blur", test, "blur"), ("occlusion", test, "occlusion"),
              ("dark", test, "dark"), ("plantdoc", field_test, None)]
    for name, items, corruption in splits:
        print(f"Đánh giá {name}: {len(items)} ảnh", flush=True)

        def transform(image):
            if corruption is not None:
                image = image.resize((cfg["img_size"], cfg["img_size"]), Image.Resampling.BILINEAR)
                image = evaluation.perturb_image(image, corruption)
            return eval_transform(image)

        logits, probabilities, mi, labels = evaluation.predict(
            model, loader(LeafDataset(items, transform)), device, cfg["T"]
        )
        correct = probabilities.argmax(axis=1) == labels
        entropy = predictive_entropy(probabilities)
        accepted = entropy <= cfg["tau"]
        scores = {"softmax": softmax(logits, axis=1),
                  "temperature": softmax(logits / cfg["temperature"], axis=1),
                  "mc_dropout": probabilities}
        for method, distributions in scores.items():
            summary, coverage, risk = evaluation.vision_metrics(distributions, labels)
            auroc_mi = float(roc_auc_score(~correct, mi)) if method == "mc_dropout" and (
                0 < correct.sum() < len(correct)
            ) else None
            comparisons.append({"split": name, "method": method, **summary, "auroc_mi": auroc_mi})
            curves.extend(
                {"split": name, "method": method, "coverage": cov, "risk": error}
                for cov, error in zip(coverage, risk)
            )
            metrics.update({f"{name}_{method}_{metric}": value for metric, value in summary.items()
                            if value is not None})
        if name in ("plantvillage", "plantdoc"):
            metrics[f"{name}_accuracy"] = float(correct.mean())
            metrics[f"{name}_coverage"] = float(accepted.mean())
            if accepted.any():
                metrics[f"{name}_selective_risk"] = float(1 - correct[accepted].mean())
        if name == "plantdoc":
            _, likelihoods = likelihood_matrix(load_kg(KG_PATH), CLASSES)
            active = evaluation.active_metrics(probabilities, labels, cfg["tau"], likelihoods, seed=cfg["seed"])
            evaluation.write_csv(output_dir / "active_simulated.csv", active)
            metrics.update({f"active_simulated_{row['strategy']}_{key}": row[key] for row in active
                            for key in ("n", "accuracy", "macro_f1", "mean_questions")
                            if row[key] is not None})
            evaluation.write_csv(output_dir / "plantdoc_probabilities.csv", [
                {"image_id": "/".join(Path(item[0]).parts[-3:]), "label": CLASSES[label],
                 **dict(zip(CLASSES, p)), "entropy": h}
                for item, label, p, h in zip(items, labels, probabilities, entropy)
            ])

    evaluation.write_csv(output_dir / "vision_metrics.csv", comparisons)
    evaluation.write_csv(output_dir / "risk_coverage.csv", curves)
    evaluation.plot_vision(output_dir, curves, validation, cfg["tau"])

    (output_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics
