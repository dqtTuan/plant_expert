"""Evaluation suite comparing Vector-only RAG vs Hybrid Document GraphRAG."""
from __future__ import annotations

import csv
import time

from plant_expert.advice.doc_rag import DocGraphRAGPipeline
from plant_expert.data.doc_config import DocRAGSettings, load_doc_settings

EVAL_QUESTIONS = [
    ("Cam", "Bệnh vàng lá gân xanh trên cam có triệu chứng gì và biện pháp xử lý?"),
    ("Bí đỏ", "Bệnh phấn trắng trên bí đỏ xuất hiện vào giai đoạn nào?"),
    ("Cà chua", "Bệnh đốm lá vi khuẩn trên cà chua lây lan và phòng trừ thế nào?"),
    ("Khoai tây", "Biện pháp quản lý tổng hợp IPM phòng trừ bệnh mốc sương khoai tây là gì?"),
    ("Nho", "Các bệnh nấm phổ biến trên cây nho và cách phòng ngừa?"),
]


def run_doc_eval(settings: DocRAGSettings | None = None, force_local: bool = False) -> None:
    cfg = settings or load_doc_settings()
    pipe = DocGraphRAGPipeline(settings=cfg, force_local=force_local)
    out_csv = cfg.data_dir / "eval_report.csv"

    print(f"=== ĐÁNH GIÁ VECTOR vs HYBRID GRAPHRAG (backend={pipe.backend}) ===")
    rows = []
    for crop, question in EVAL_QUESTIONS:
        print(f"\n[Cây: {crop}] {question}")
        for mode in ("vector", "hybrid"):
            t0 = time.time()
            res = pipe.ask(question, mode=mode, crop_hint=crop, top_k=4)
            dt = time.time() - t0
            top1 = res["chunks"][0][0] if res["chunks"] else 0.0
            n_facts = len(res["graph_facts"])
            print(f"  - {mode:6s} | {dt:4.1f}s | top1={top1:.3f} | facts={n_facts:2d} | {res['answer'].replace(chr(10), ' ')[:140]}...")
            rows.append(
                {
                    "crop": crop,
                    "question": question,
                    "mode": mode,
                    "backend": res["backend"],
                    "latency_s": round(dt, 2),
                    "top1_score": round(top1, 4),
                    "graph_facts_count": n_facts,
                    "sources": "; ".join(res["sources"][:3]),
                    "answer": res["answer"],
                }
            )

    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n✅ Đã lưu báo cáo: {out_csv}")
