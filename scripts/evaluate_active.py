"""Score the active-questioning comparison with annotated symptoms."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from plant_expert.data.kg import likelihood_matrix, load_kg
from plant_expert.training.evaluation import active_metrics, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path, help="CSV with image_id, symptom_id, answer")
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/training"))
    parser.add_argument("--out", type=Path, default=Path("experiments/out/active_observed.csv"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = json.loads((args.artifacts / "config.json").read_text(encoding="utf-8"))
    classes = config["classes"]
    symptoms, likelihoods = likelihood_matrix(load_kg(), classes)
    with (args.artifacts / "plantdoc_probabilities.csv").open(encoding="utf-8", newline="") as file:
        cases = list(csv.DictReader(file))
    ids = {case["image_id"]: i for i, case in enumerate(cases)}
    symptom_ids = {symptom: i for i, symptom in enumerate(symptoms)}
    observations = np.full((len(cases), len(symptoms)), "", dtype="<U7")
    with args.answers.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            case, symptom, value = row["image_id"], row["symptom_id"], row["answer"].strip().casefold()
            if case not in ids or symptom not in symptom_ids or value not in ("yes", "no", "unknown"):
                parser.error(f"Nhãn triệu chứng không hợp lệ tại {case}/{symptom}.")
            index = (ids[case], symptom_ids[symptom])
            if observations[index]:
                parser.error(f"Trùng nhãn triệu chứng tại {case}/{symptom}.")
            observations[index] = value

    tau = config["tau"]
    for i, case in enumerate(cases):
        if float(case["entropy"]) > tau and (observations[i] == "").any():
            parser.error(f"Thiếu quan sát cho {case['image_id']}. Dùng unknown cho triệu chứng chưa rõ.")
    probabilities = np.array([[float(case[name]) for name in classes] for case in cases])
    labels = np.array([classes.index(case["label"]) for case in cases])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, active_metrics(
        probabilities, labels, tau, likelihoods, seed=args.seed, observations=observations
    ))


if __name__ == "__main__":
    main()
