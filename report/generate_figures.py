"""Generate vector PDF figures from real experiment logs in d:/plant_expert."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 10.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for row in reader:
            rows.append({k.strip(): v.strip() for k, v in row.items()})
        return rows


def generate_vision_training() -> Path:
    det_rows = read_csv_rows(REPO_ROOT / "artifacts/model/detector/plant_yolo26s/results.csv")
    det_ep = [int(float(r["epoch"])) for r in det_rows]
    det_map50 = [float(r["metrics/mAP50(B)"]) * 100 for r in det_rows]
    det_map5095 = [float(r["metrics/mAP50-95(B)"]) * 100 for r in det_rows]

    best_idx = int(np.argmax(det_map50))
    best_ep = det_ep[best_idx]
    best_m50 = det_map50[best_idx]
    best_m5095 = det_map5095[best_idx]

    cls_rows = read_csv_rows(REPO_ROOT / "artifacts/model/classifier/runs/plant_cls/results.csv")
    cls_ep = [int(float(r["epoch"])) for r in cls_rows]
    cls_tloss = [float(r["train/loss"]) for r in cls_rows]
    cls_vloss = [float(r["val/loss"]) for r in cls_rows]
    cls_top1 = [float(r["metrics/accuracy_top1"]) * 100 for r in cls_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.65), dpi=300)

    # Panel (a): Detector mAP
    ax1.plot(det_ep, det_map50, color="#1B6B4F", lw=2.0, marker="o", ms=3.0, label="mAP@50 (Val)")
    ax1.plot(det_ep, det_map5095, color="#2B6CB0", lw=2.0, marker="s", ms=2.8, label="mAP@50-95 (Val)")
    ax1.axvline(best_ep, color="#B83227", ls=":", lw=1.4, label=f"Best epoch {best_ep}")
    ax1.scatter([best_ep], [best_m50], color="#B83227", zorder=5, s=38)
    ax1.annotate(
        f"{best_m50:.1f}%",
        xy=(best_ep, best_m50),
        xytext=(best_ep - 6.8, best_m50 + 4.0),
        fontsize=8.8,
        color="#B83227",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#B83227", lw=0.9),
    )
    ax1.annotate(
        f"{best_m5095:.1f}%",
        xy=(best_ep, best_m5095),
        xytext=(best_ep + 1.5, best_m5095 - 7.5),
        fontsize=8.6,
        color="#2B6CB0",
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#2B6CB0", lw=0.8),
    )
    ax1.set_title("(a) YOLO26s Detect — mAP trên tập Val (36 epochs)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("mAP (%)")
    ax1.set_xlim(0, 37)
    ax1.set_ylim(0, 76)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CBD5E0")

    # Panel (b): Classifier loss + Top-1 accuracy
    l1, = ax2.plot(cls_ep, cls_tloss, color="#1B6B4F", lw=2.0, label="Train loss")
    l2, = ax2.plot(cls_ep, cls_vloss, color="#C05621", lw=2.0, ls="--", label="Val loss")
    ax2.set_title("(b) YOLO26s-cls — Loss & Top-1 Accuracy (50 epochs)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.set_xlim(0, 51)
    ax2.set_ylim(0, 0.56)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_color("#2B6CB0")
    l3, = ax2_r.plot(cls_ep, cls_top1, color="#2B6CB0", lw=2.0, label="Val Top-1 Acc (%)")
    ax2_r.set_ylabel("Top-1 Accuracy (%)", color="#2B6CB0")
    ax2_r.tick_params(axis="y", colors="#2B6CB0")
    ax2_r.set_ylim(92.0, 100.6)
    ax2_r.grid(False)

    ax2.legend(
        handles=[l1, l2, l3],
        loc="center right",
        bbox_to_anchor=(0.98, 0.45),
        frameon=True,
        framealpha=0.92,
        edgecolor="#CBD5E0",
    )

    fig.tight_layout(w_pad=2.4)
    out = OUT_DIR / "fig_vision_training.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


def generate_llm_graphrag() -> Path:
    # Exact values extracted from notebooks/exploratory/train-lora-llm.ipynb
    epochs = [1, 2, 3, 4, 5]
    eval_loss = [0.4104, 0.3011, 0.2527, 0.2262, 0.2270]
    eval_acc = [89.89, 92.57, 93.93, 94.89, 95.12]

    # Read exp3_summary.csv
    exp_rows = {r["mode"]: r for r in read_csv_rows(REPO_ROOT / "experiments/out/exp3_summary.csv")}
    mode_order = ["llm", "naive", "graph"]
    mode_labels = ["LLM thuần", "Naive RAG", "GraphRAG"]
    faith = [float(exp_rows[m]["faithfulness"]) * 100 for m in mode_order]
    contra = [float(exp_rows[m]["contra_hit_rate"]) * 100 for m in mode_order]
    halluc = [float(exp_rows[m]["halluc_rate"]) * 100 for m in mode_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.65), dpi=300)

    # Panel (a): QLoRA evaluation curve
    l1, = ax1.plot(epochs, eval_loss, color="#C05621", lw=2.2, marker="o", ms=5.5, label="Eval loss")
    ax1.set_title("(a) Hội tụ tinh chỉnh QLoRA (Qwen3-4B, 5 epochs)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Loss", color="#C05621")
    ax1.tick_params(axis="y", colors="#C05621")
    ax1.set_xticks(epochs)
    ax1.set_ylim(0.18, 0.45)
    for x, y in zip(epochs, eval_loss):
        offset_y = -0.024 if x in (2, 4) else 0.013
        ax1.text(x, y + offset_y, f"{y:.4f}", ha="center", fontsize=8.0, color="#9C4221")

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_color("#1B6B4F")
    l2, = ax1_r.plot(epochs, eval_acc, color="#1B6B4F", lw=2.2, ls="--", marker="s", ms=5.0, label="Token Acc (%)")
    ax1_r.set_ylabel("Eval Token Accuracy (%)", color="#1B6B4F")
    ax1_r.tick_params(axis="y", colors="#1B6B4F")
    ax1_r.set_ylim(88.5, 96.5)
    ax1_r.grid(False)
    for x, y in zip(epochs, eval_acc):
        offset_y = -0.62 if x == 1 else (0.58 if x == 2 else 0.34)
        ax1_r.text(x, y + offset_y, f"{y:.2f}%", ha="center", fontsize=8.0, color="#1B6B4F")

    ax1.legend(
        handles=[l1, l2],
        loc="center right",
        bbox_to_anchor=(0.98, 0.46),
        frameon=True,
        framealpha=0.92,
        edgecolor="#CBD5E0",
    )

    # Panel (b): GraphRAG benchmark grouped bars
    x = np.arange(len(mode_labels))
    w = 0.27
    b1 = ax2.bar(x - w, faith, w, color="#2B6CB0", label="Faithfulness (↑)", edgecolor="white", lw=0.6)
    b2 = ax2.bar(x, contra, w, color="#1B6B4F", label="Contra-hit (↑)", edgecolor="white", lw=0.6)
    b3 = ax2.bar(x + w, halluc, w, color="#B83227", label="Hallucination (↓)", edgecolor="white", lw=0.6)

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            lbl = "100%" if abs(h - 100.0) < 0.05 else f"{h:.1f}%"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.8,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#1A202C",
            )

    ax2.set_title("(b) So sánh 3 chế độ tư vấn (n = 30 câu hỏi)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(mode_labels)
    ax2.set_ylabel("Tỷ lệ (%)")
    ax2.set_ylim(0, 118)
    ax2.legend(loc="upper left", ncol=3, fontsize=7.8, frameon=True, framealpha=0.92, edgecolor="#CBD5E0",
               columnspacing=0.9, handletextpad=0.4)

    fig.tight_layout(w_pad=2.4)
    out = OUT_DIR / "fig_llm_graphrag.pdf"
    fig.savefig(out, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = generate_vision_training()
    p2 = generate_llm_graphrag()
    print(f"Generated: {p1} ({p1.stat().st_size} bytes)")
    print(f"Generated: {p2} ({p2.stat().st_size} bytes)")
