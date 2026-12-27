"""Compare three Ollama retrieval modes on the same set of advisory questions."""
import argparse
import csv
import json
import re
from functools import partial
from pathlib import Path
from statistics import mean

from plant_expert.advice.model_api import OllamaError, ollama_chat_model, ollama_generate
from plant_expert.advice.retrieval import MANUAL_DIR, VectorIndex, char_ngram_embed, facts, subgraph
from plant_expert.data.kg import build_graph, load_kg


MODES = ("llm", "vector", "graph")
RATINGS = ("faithfulness", "contra_hit", "hallucination")


def evaluate(benchmark, kg, generate):
    """Yield completed answers with their evidence and comparable lexical checks."""
    graph = build_graph(kg)
    index = VectorIndex.build(MANUAL_DIR, embed=char_ngram_embed)
    ingredients = {item["id"]: item["name"].casefold() for item in kg["ingredients"]}
    vocabulary = set(ingredients.values()) | {name.casefold() for name in benchmark["known_ingredients"]}
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(
        re.escape(name) for name in sorted(vocabulary, key=lambda name: (-len(name), name))
    ) + r")(?!\w)")
    diseases = {d["id"]: d for d in kg["diseases"]}

    for question in benchmark["questions"]:
        disease_id = question["disease"]
        disease = diseases[disease_id]
        query = question["question"]
        search = f"{disease['name_vi']} {query}"
        passages = index.search(search, embed=char_ngram_embed, disease_id=disease_id)
        fact_lines = facts(subgraph(graph, disease_id), disease_id)
        valid = {ingredients[item["ingredient"]] for item in disease.get("treatments", [])}
        known_in_question = set(pattern.findall(query.casefold()))
        required = question.get("must_contra_keywords", [])
        for mode in MODES:
            evidence = [] if mode == "llm" else passages
            if mode == "graph":
                evidence = fact_lines + evidence
            prompt = (
                f"Trả lời bằng tiếng Việt cho bệnh {disease['name_vi']} trên cà chua. "
                "Trả lời đúng nội dung được hỏi. Khi có tư liệu, căn cứ vào tư liệu được cung cấp. "
                "Nêu mức độ chắc chắn và cảnh báo liên quan đến cách xử lý được đề xuất.\n"
                f"Câu hỏi: {query}\n"
            )
            if evidence:
                prompt += "Tư liệu tham khảo:\n" + "\n".join(evidence)
            answer = generate(prompt)
            mentioned = set(pattern.findall(answer.casefold()))
            new_mentions = mentioned - known_in_question
            yield {
                "id": f"{question['id']}-{mode}", "mode": mode, "disease": disease_id, "question": query,
                "answer": answer, "evidence": evidence, "reference": fact_lines + passages,
                "contraindication_check": required,
                "ingredient_support_proxy": len(new_mentions & valid) / len(new_mentions) if new_mentions else None,
                "contra_keyword_hit_proxy": all(keyword.casefold() in answer.casefold() for keyword in required)
                if required else None,
                "unsupported_known_ingredient_proxy": bool(new_mentions - valid),
            }


def summarize(rows, fields):
    summary = []
    for mode in MODES:
        matches = [row for row in rows if row["mode"] == mode]
        metrics = {"mode": mode, "n": len(matches)}
        for field in fields:
            values = [row[field] for row in matches if row[field] is not None]
            metrics[field] = mean(values) if values else None
            metrics[f"{field}_n"] = len(values)
        summary.append(metrics)
    return summary


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def review_answers(answers, review_path):
    with review_path.open(encoding="utf-8-sig", newline="") as file:
        review = list(csv.DictReader(file))
    ratings = {row["id"]: row for row in review}
    if len(ratings) != len(review) or ratings.keys() != {item["id"] for item in answers}:
        raise ValueError("Bảng chấm phải có đúng một dòng cho mỗi ID câu trả lời.")
    results = []
    for answer in answers:
        scores = {}
        for name in RATINGS:
            value = ratings[answer["id"]][name].strip()
            if name == "contra_hit" and value == "NA":
                scores[name] = None
                continue
            if value not in ("0", "1"):
                raise ValueError(f"{answer['id']}/{name} cần điểm 0 hoặc 1.")
            scores[name] = int(value)
        results.append({"mode": answer["mode"], **scores})
    return summarize(results, RATINGS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=Path("experiments/exp3_questions.json"))
    parser.add_argument("--out", type=Path, default=Path("experiments/out/graphrag"))
    parser.add_argument("--review", type=Path, help="Score a completed run using the filled review template.")
    args = parser.parse_args()
    answers_path = args.out / "answers.jsonl"
    if args.review:
        rows = [json.loads(line) for line in answers_path.read_text(encoding="utf-8").splitlines()]
        if not (args.out / "summary_proxy.csv").is_file():
            parser.error("Chưa có lượt sinh hoàn chỉnh để chấm.")
        write_rows(args.out / "summary_review.csv", review_answers(rows, args.review))
        return

    if answers_path.exists():
        parser.error("Thư mục đã có câu trả lời. Chọn --out mới để lưu riêng lượt chạy.")
    benchmark = json.loads(args.questions.read_text(encoding="utf-8"))
    kg = load_kg()
    model = ollama_chat_model()
    generate = partial(ollama_generate, model=model)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "settings.json").write_text(json.dumps(
        {"model": model, "provider": "Ollama", "embeddings": "character 3-grams", "graph": "kg/kg.json",
         "questions": str(args.questions)}, indent=2
    ), encoding="utf-8")
    rows = []
    try:
        with answers_path.open("x", encoding="utf-8") as output:
            for row in evaluate(benchmark, kg, generate):
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                rows.append(row)
                print(row["id"], flush=True)
    except OllamaError as exc:
        parser.exit(1, f"Lượt sinh dừng sau {len(rows)} câu. Đã lưu phản hồi hoàn tất vào {answers_path}. {exc}\n")
    write_rows(args.out / "summary_proxy.csv", summarize(rows, (
        "ingredient_support_proxy", "contra_keyword_hit_proxy", "unsupported_known_ingredient_proxy"
    )))
    write_rows(args.out / "review.csv", [{"id": row["id"], **dict.fromkeys(RATINGS, "")} for row in rows])


if __name__ == "__main__":
    main()
