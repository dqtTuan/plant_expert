"""Unified CLI entrypoint: `python -m plant_expert <command>`."""
from __future__ import annotations

import argparse
import sys

from plant_expert.advice.doc_eval import run_doc_eval
from plant_expert.advice.doc_rag import DocGraphRAGPipeline, build_doc_vectors, check_doc_connections
from plant_expert.data.doc_ingest import run_ingest
from plant_expert.data.doc_kg import extract_kg, push_to_neo4j


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m plant_expert", description="Plant Expert Document GraphRAG CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check", help="Kiểm tra tài liệu, Ollama và Neo4j AuraDB")
    p_ingest = sub.add_parser("ingest", help="Đọc và cắt đoạn tài liệu -> data/doc_rag/chunks.jsonl")
    p_ingest.add_argument("--method", choices=("semantic", "recursive"), default=None, help="Phương pháp chunking (mặc định: semantic)")
    sub.add_parser("embed", help="Tạo vector bge-m3 -> data/doc_rag/vectors.npz")

    p_kg = sub.add_parser("extract-kg", help="Trích xuất Đồ thị Tri thức -> data/doc_rag/kg_triples.jsonl")
    p_kg.add_argument("--limit", type=int, default=0, help="Số chunk chạy đợt này (0 = tất cả)")
    p_kg.add_argument("--lang", choices=("all", "vi", "en"), default="all")
    p_kg.add_argument("--crop", type=str, default=None)

    p_push = sub.add_parser("push-neo4j", help="Đẩy LabChunk + Vector Index + KG lên Neo4j AuraDB")
    p_push.add_argument("--clear", action="store_true", help="Xóa dữ liệu LabChunk/LabEntity cũ trước khi nạp")

    p_ask = sub.add_parser("ask", help="Hỏi đáp trực tiếp bằng Document GraphRAG")
    p_ask.add_argument("question", type=str)
    p_ask.add_argument("--mode", choices=("hybrid", "vector"), default="hybrid")
    p_ask.add_argument("--crop", type=str, default=None)
    p_ask.add_argument("--local", action="store_true")

    p_eval = sub.add_parser("eval", help="Chạy đánh giá so sánh Vector vs Hybrid GraphRAG")
    p_eval.add_argument("--local", action="store_true")

    args = parser.parse_args()
    if args.cmd == "check":
        return 0 if check_doc_connections() else 1
    if args.cmd == "ingest":
        run_ingest(method=args.method)
    elif args.cmd == "embed":
        build_doc_vectors()
    elif args.cmd == "extract-kg":
        extract_kg(limit=args.limit, lang=args.lang, crop=args.crop)
    elif args.cmd == "push-neo4j":
        push_to_neo4j(clear_lab=args.clear)
    elif args.cmd == "ask":
        pipe = DocGraphRAGPipeline(force_local=args.local)
        res = pipe.ask(args.question, mode=args.mode, crop_hint=args.crop)
        print(f"=== GRAPHRAG ({res['backend']} | mode={res['mode']}) ===\n")
        print(res["answer"])
    elif args.cmd == "eval":
        run_doc_eval(force_local=args.local)
    return 0


if __name__ == "__main__":
    sys.exit(main())
