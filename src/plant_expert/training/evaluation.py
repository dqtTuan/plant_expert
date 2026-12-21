"""Reproducible vision and active-questioning comparisons."""
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import ImageDraw, ImageEnhance, ImageFilter
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.metrics import f1_score, roc_auc_score

from plant_expert.diagnosis import bayes, vision


def perturb_image(image, corruption):
    if corruption == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=3))
    if corruption == "dark":
        return ImageEnhance.Brightness(image).enhance(0.45)
    if corruption == "occlusion":
        image = image.copy()
        w, h = image.size
        ImageDraw.Draw(image).rectangle(
            (int(w * 0.30), int(h * 0.30), int(w * 0.70), int(h * 0.70)), fill=(0, 0, 0)
        )
    return image


@torch.no_grad()
def predict(model, loader, device, passes):
    logits, mean_probs, mutual_info, labels = [], [], [], []
    for images, batch_labels in loader:
        images = images.to(device)
        logits.append(model.eval()(images).cpu().numpy())
        samples = vision.mc_predict(model, images, T=passes)
        mean_probs.append(samples.mean(axis=0))
        mutual_info.append(vision.mutual_info(samples))
        labels.append(batch_labels.numpy())
    return tuple(np.concatenate(values) for values in (logits, mean_probs, mutual_info, labels))


def fit_temperature(logits, labels):
    row = np.arange(len(labels))

    def nll(log_temperature):
        return -log_softmax(logits / np.exp(log_temperature), axis=1)[row, labels].mean()

    optimum = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20)), method="bounded")
    return float(np.exp(optimum.x))


def risk_coverage(entropy, errors):
    order = np.argsort(entropy)
    ordered_entropy = entropy[order]
    ends = np.flatnonzero(np.r_[np.diff(ordered_entropy) > 0, True])
    counts = ends + 1
    return counts / len(errors), np.cumsum(errors[order])[ends] / counts


def vision_metrics(probabilities, labels):
    errors = probabilities.argmax(axis=1) != labels
    confidence = probabilities.max(axis=1)
    bins = np.minimum((confidence * 15).astype(int), 14)
    # Summing signed confidence gaps per bin and then taking each absolute value gives ECE.
    ece = abs(np.bincount(bins, weights=confidence - (~errors))).sum() / len(labels)
    entropy = vision.predictive_entropy(probabilities)
    coverage, risk = risk_coverage(entropy, errors)
    return {
        "accuracy": float(1 - errors.mean()),
        "ece": float(ece),
        "auroc_error": float(roc_auc_score(errors, entropy)) if 0 < errors.sum() < len(errors) else None,
        "aurc": float(risk @ np.diff(np.r_[0, coverage])),
    }, coverage, risk


def active_metrics(probabilities, labels, threshold, likelihoods, *, seed, observations=None):
    entropy = vision.predictive_entropy(probabilities)
    hard_cases = np.flatnonzero(entropy > threshold)
    rng = np.random.default_rng(seed)
    outcomes = {strategy: [] for strategy in ("vision", "random", "information_gain")}
    for i in hard_cases:
        p = probabilities[i]
        outcomes["vision"].append((int(p.argmax()), 0, False))
        if observations is None:
            simulated = np.clip(likelihoods[:, labels[i]] + rng.normal(0, 0.10, len(likelihoods)), 0, 1)
            responses = np.where(rng.random(len(likelihoods)) < simulated, "yes", "no")
            responses = np.where(rng.random(len(likelihoods)) < 0.10, "unknown", responses)
        else:
            responses = observations[i]
        for strategy in ("random", "information_gain"):
            state = bayes.start(p, entropy[i], threshold)
            while (question := bayes.next_question(state, likelihoods)) is not None:
                if strategy == "random":
                    question = int(rng.choice([s for s in range(len(likelihoods)) if s not in state.asked]))
                state = bayes.answer(state, question, responses[question], likelihoods)
            predicted, _, confirmed = bayes.final(state)
            outcomes[strategy].append((predicted, len(state.asked), confirmed))

    truth = labels[hard_cases]
    results = []
    for strategy, rows in outcomes.items():
        summary = {"strategy": strategy, "source": "simulated" if observations is None else "observed",
                   "n": len(truth), "accuracy": None, "macro_f1": None, "mean_questions": None,
                   "confirmation_rate": None}
        if rows:
            predicted, questions, confirmed = zip(*rows)
            summary.update(
                accuracy=float((predicted == truth).mean()),
                macro_f1=float(f1_score(truth, predicted, average="macro", zero_division=0)),
                mean_questions=float(np.mean(questions)),
                confirmation_rate=float(np.mean(confirmed)) if strategy != "vision" else None,
            )
        results.append(summary)
    return results


def write_csv(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_vision(output_dir, curves, validation, tau):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    splits = list(dict.fromkeys(row["split"] for row in curves))
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained",
                             sharex=True, sharey=True)
    for split, ax in zip(splits, axes.flat):
        for method in ("softmax", "temperature", "mc_dropout"):
            points = [row for row in curves if row["split"] == split and row["method"] == method]
            ax.step([p["coverage"] for p in points], [p["risk"] for p in points], where="pre", label=method)
        ax.set(title=split, xlim=(0, 1), ylim=(0, 1))
        ax.label_outer()
    for ax in list(axes.flat)[len(splits):]:
        ax.axis("off")
    axes.flat[0].legend()
    fig.supxlabel("Coverage")
    fig.supylabel("Selective risk")
    fig.savefig(output_dir / "risk_coverage.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(validation), figsize=(5 * len(validation), 4),
                             layout="constrained", squeeze=False)
    for (domain, (probs, labels)), ax in zip(validation.items(), axes.flat):
        entropy = vision.predictive_entropy(probs)
        correct = probs.argmax(axis=1) == labels
        ax.hist([entropy[correct], entropy[~correct]], bins=15, label=["Đúng", "Sai"])
        if tau >= 0:
            ax.axvline(tau, linestyle="--", color="black", label=f"τ = {tau:.3f}")
        ax.set(title=domain, xlabel="Entropy (nat)", ylabel="Số ảnh")
        ax.legend()
    if tau < 0:
        fig.suptitle("Không có ngưỡng đạt rủi ro mục tiêu")
    fig.savefig(output_dir / "validation_entropy.png", dpi=150)
    plt.close(fig)
