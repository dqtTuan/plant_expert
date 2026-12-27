"""Train and evaluate the crop detector using audited labels and local weights."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


def score_test(detector, dataset, args, output, name, provenance):
    test = detector.val(
        data=str(dataset), split="test", imgsz=args.imgsz, batch=args.batch, device=args.device,
        workers=args.workers, rect=False, plots=False, project=str(output), name=name,
    )
    per_class = {}
    for rank, category in enumerate(test.box.ap_class_index):
        precision, recall, map50, map50_95 = test.box.class_result(rank)
        per_class[detector.names[int(category)]] = {
            "instances": int(test.nt_per_class[int(category)]),
            "precision": float(precision), "recall": float(recall),
            "map50": float(map50), "map50_95": float(map50_95),
        }
    return {
        "box_provenance": provenance,
        "metrics": {name: float(value) for name, value in test.results_dict.items()},
        "per_class": per_class,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--imgsz", type=int, default=192)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=2, help="Training data loader workers")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--allow-new-classes", action="store_true")
    parser.add_argument("--device", default="cpu", help="cpu or the index of one NVIDIA CUDA GPU, for example 0")
    parser.add_argument("--resume", action="store_true", help="Continue the unfinished checkpoint passed as --weights")
    args = parser.parse_args()

    dataset = args.dataset.resolve(strict=True)
    weights = args.weights.resolve(strict=True)
    output = args.output.resolve()
    if dataset.suffix != ".yaml" or weights.suffix != ".pt":
        parser.error("--dataset must be a local YAML file and --weights a local PT file")
    if not (dataset.parent / "audit.json").is_file() or not (dataset.parent / "manifest.csv").is_file():
        parser.error("An audit report and split manifest are required next to the dataset YAML")
    audit = json.loads(dataset.with_name("audit.json").read_text(encoding="utf-8"))
    background = audit.get("background_removal")
    if background:
        from plant_expert.data.image_background import BACKGROUND_METHOD

        if background.get("method") != BACKGROUND_METHOD:
            parser.error("Unsupported dataset background removal method")
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.epochs < 2:
        parser.error("Use at least two epochs for a training run")
    if not 0 < args.learning_rate < 1:
        parser.error("--learning-rate must be between 0 and 1")
    if args.device != "cpu" and (not args.device.isascii() or not args.device.isdecimal()):
        parser.error("--device must be cpu or an NVIDIA GPU index such as 0")

    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    import torch

    if args.device != "cpu" and (not torch.cuda.is_available() or int(args.device) >= torch.cuda.device_count()):
        if torch.version.cuda is None:
            gpu_env = Path(__file__).resolve().parents[1] / ".venv-gpu"
            gpu_python = gpu_env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            if gpu_python.is_file() and Path(sys.prefix).resolve() != gpu_env.resolve():
                print(f"Starting GPU training with {gpu_python}", flush=True)
                command = [str(gpu_python), "-u", str(Path(__file__).resolve()), *sys.argv[1:]]
                raise SystemExit(subprocess.run(command, check=False).returncode)
        parser.error(f"CUDA device {args.device} is unavailable in PyTorch {torch.__version__} "
                     f"(CUDA build: {torch.version.cuda}). Use a CUDA-enabled environment or --device cpu.")
    from ultralytics import YOLO, __version__

    initial = YOLO(str(weights))
    fine_tuning = initial.task == "detect"
    if args.resume:
        checkpoint = initial.ckpt or {}
        saved = checkpoint.get("train_args") or {}
        if not fine_tuning or checkpoint.get("epoch", -1) < 0 or checkpoint.get("optimizer") is None:
            parser.error("--resume requires an unfinished detection checkpoint with optimizer state")
        if checkpoint["epoch"] + 1 >= saved.get("epochs", 0):
            parser.error("This checkpoint has already reached its saved epoch count")
        if Path(saved.get("data", "")).resolve() != dataset:
            parser.error("--resume must use the same dataset YAML as the checkpoint")
        args.epochs, args.learning_rate, args.seed = saved["epochs"], saved["lr0"], saved["seed"]
    if fine_tuning:
        from yaml import safe_load

        labels = safe_load(dataset.read_text(encoding="utf-8"))["names"]
        prior = dict(initial.names)
        extends_classes = args.allow_new_classes and len(labels) > len(prior) and all(
            labels.get(index) == label for index, label in prior.items()
        )
        if labels != prior and not extends_classes:
            raise ValueError("Detector class IDs must match the dataset or be its unchanged prefix.")
    model = initial if fine_tuning else YOLO("yolo26s.yaml", task="detect").load(str(weights))
    warmup = {"warmup_epochs": 1.0, "warmup_bias_lr": args.learning_rate} if fine_tuning else {}
    augmentation = dict(mosaic=0.0, mixup=0.0, cutmix=0.0, copy_paste=0.0,
                        fliplr=0.5, flipud=0.0, degrees=0.0, translate=0.05,
                        scale=0.15, shear=0.0, perspective=0.0,
                        hsv_h=0.01, hsv_s=0.25, hsv_v=0.2, bgr=0.0)
    print(f"Training dataset: {dataset}", flush=True)
    split_counts = audit.get("source_and_split_counts", {}).values()
    counts = {split: sum(source.get(split, 0) for source in split_counts) for split in ("train", "val", "test")}
    if any(counts.values()):
        print(" | ".join(f"{split}: {count:,} images" for split, count in counts.items()), flush=True)

    output.mkdir(parents=True, exist_ok=False)
    fit = output / "fit"
    if args.resume:
        (fit / "weights").mkdir(parents=True)
        previous_fit = weights.parent.parent
        for name in ("results.csv", "weights/best.pt"):
            previous = previous_fit / name
            if previous.is_file():
                shutil.copyfile(previous, fit / name)
        model.train(resume=True, data=str(dataset), save_dir=str(fit), device=args.device,
                    batch=args.batch, imgsz=args.imgsz, workers=args.workers, plots=False)
    else:
        # Ultralytics shuffles the training loader when rectangular batching is disabled.
        model.train(
            data=str(dataset), project=str(output), name="fit", epochs=args.epochs, imgsz=args.imgsz,
            batch=args.batch, device=args.device, workers=args.workers, optimizer="AdamW", lr0=args.learning_rate,
            seed=args.seed, deterministic=True, amp=False, plots=False,
            cache=False, val=True, save=True, rect=False, **augmentation, **warmup,
        )
    best = Path(model.trainer.best)
    detector = YOLO(str(best), task="detect")
    classes = {int(index): name for index, name in detector.names.items()}
    if "annotation_counts" in audit:
        test_key = "archive_test_agreement"
        test_description = (
            "Archive test duplicates validation. Labels include detector-proposed boxes. "
            "These scores measure label agreement on this split."
        )
    else:
        test_key = "plantvillage_mask_test"
        test_description = "Boxes derived from masks with the same method used for training."
    evaluation = {
        test_key: score_test(detector, dataset, args, output, "mask_test", test_description),
        "training_results": "fit/results.csv",
        "selection": "best validation fitness, test evaluated afterward",
    }
    field_dataset = dataset.with_name("field_dataset.yaml")
    if field_dataset.is_file():
        evaluation["plantdoc_reviewed_test"] = score_test(
            detector, field_dataset, args, output, "reviewed_field_test",
            "Separate source and manually drawn leaf boxes; disease classes are PlantDoc source labels.",
        )
    pseudo_dataset = dataset.with_name("pseudo_validation.yaml")
    if pseudo_dataset.is_file():
        evaluation["pseudo_validation_agreement"] = score_test(
            detector, pseudo_dataset, args, output, "pseudo_val",
            "Auto-box agreement on validation images used for model selection; no independent test.",
        )
    disease_test = dataset.with_name("disease_test.yaml")
    if disease_test.is_file():
        evaluation["disease_auto_box_test"] = score_test(
            detector, disease_test, args, output, "disease_test",
            "Original test split; box geometry is automatic and disease labels come from the source.",
        )
    reviewed_disease_test = dataset.with_name("reviewed_disease_test.yaml")
    if reviewed_disease_test.is_file():
        evaluation["disease_visually_checked_box_test"] = score_test(
            detector, reviewed_disease_test, args, output, "disease_test_reviewed",
            "Visually checked auto-box geometry on held-out images; disease labels remain source labels.",
        )
    (output / "evaluation.json").write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    config = {
        "architecture": Path(getattr(detector.model, "yaml", {}).get("yaml_file") or "yolo26s.yaml").stem,
        "task": "detect",
        "classes": classes,
        "box_target": "One individually visible crop leaf blade or leaflet",
        "imgsz": args.imgsz,
        "confidence": 0.25,
        "iou": 0.70,
        "epochs_requested": args.epochs,
        "initial_learning_rate": args.learning_rate,
        "seed": args.seed,
        "torch_version": str(torch.__version__),
        "ultralytics_version": __version__,
        "device": args.device,
        "resumed": args.resume,
        "dataset": str(dataset),
        "manifest_sha256": hashlib.sha256((dataset.parent / "manifest.csv").read_bytes()).hexdigest(),
        "initial_weights": str(weights),
        "initial_weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "preprocessing": "RGB tensors in [0, 1]; aspect-ratio preserving bilinear resize and letterbox padding",
        "training_augmentation": augmentation,
    }
    if background:
        config["background_removal"] = background["method"]
    shutil.copyfile(best, output / "best.pt")
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evaluation[test_key]["metrics"], indent=2), flush=True)


if __name__ == "__main__":
    main()
