"""Propose leaf boxes for locally labeled crops and audit them before training."""

import argparse
import csv
import json
import os
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

from scripts.prepare_detection_data import Sample, corner_box, deduplicate, inspect_image, normalize_name

SPLITS = {"train": "train", "valid": "val"}
EXCLUDED = {
    "okra": {"fruit_rot"},
    "durian": {"fruit_rot", "stem_blight", "stem_cracking_gummosis", "pink_disease", "canker_disease"},
    "paddy": {"bacterial_panicle_blight", "dead_heart"},
    "multicrop": {"banana_bract_mosaic_virus", "banana_moko", "banana_panama", "banana_sigatoka",
                  "chilli_anthracnose", "cauliflower_bacterial_spot_rot"},
}


def iou(a, b):
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return overlap / max(1e-6, (a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - overlap)


def single_detection(result):
    scores = result.boxes.conf.cpu().numpy()
    if len(scores) == 0 or scores[0] < .32 or (len(scores) > 1 and scores[1] > .25):
        return None
    return result.boxes.xyxy[0].cpu().numpy()


def refine(image, proposal):
    height, width = image.shape[:2]
    left, top, right, bottom = proposal
    padx, pady = .1 * (right - left), .1 * (bottom - top)
    x0, y0 = max(1, int(left - padx)), max(1, int(top - pady))
    x1, y1 = min(width - 1, int(right + padx) + 1), min(height - 1, int(bottom + pady) + 1)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.grabCut(image, mask, (x0, y0, x1 - x0, y1 - y0), None, None, 2, cv2.GC_INIT_WITH_RECT)
    foreground = ((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD)).astype(np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(foreground)
    if n < 2:
        return None
    x, y, w, h, area = stats[1 + stats[1:, 4].argmax()]
    if area < .86 * foreground.sum() or not .32 <= area / (w * h) <= .94:
        return None
    if not .035 <= w * h / (width * height) <= .84 or min(w, h) < 10:
        return None
    box = np.array([x, y, x + w, y + h], dtype=float)
    if iou(proposal, box) < .66:
        return None
    return box / np.array([width, height, width, height])


def load_candidates(root, limit, focus=None, include_test=False):
    labels = yaml.safe_load((root / "multicrop.yaml").read_text(encoding="utf-8"))["names"]
    counts = Counter()
    groups = defaultdict(list)
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            source = row["source"]
            if source not in EXCLUDED or row["status"] != "copied":
                continue
            if row["role"] != "images" or (row["split"] not in SPLITS and not (
                include_test and row["split"] == "test"
            )):
                counts[source, "held-out or auxiliary image"] += 1
                continue
            if source == "multicrop":
                path = root / row["annotation"]
                ids = {int(line.split()[0]) for line in path.read_text(encoding="utf-8-sig").splitlines()
                       if line.strip()}
                if len(ids) != 1:
                    counts[source, "no single source label"] += 1
                    continue
                condition = normalize_name(labels[next(iter(ids))])
                label = condition
            else:
                condition = normalize_name(row["label"])
                label = f"{source}_{condition}"
            if condition in EXCLUDED[source]:
                counts[source, "source label or box target incompatible"] += 1
                continue
            if focus is not None and label not in focus:
                continue
            row["class_name"] = label
            groups[source, label, row["split"]].append(row)
    rng = random.Random(42)
    selected = []
    for (source, _, split), rows in sorted(groups.items()):
        rng.shuffle(rows)
        cap = limit if split == "train" else max(30, limit // 4)
        selected.extend(rows[:cap])
        counts[source, "candidate cap"] += max(0, len(rows) - cap)
    return selected, counts


def write_sheets(root, output, rows, prefix="review"):
    by_class = defaultdict(list)
    for row in rows:
        by_class[row["class_name"]].append(row)
    names = sorted(by_class)
    for start in range(0, len(names), 6):
        page = names[start:start + 6]
        sheet = Image.new("RGB", (780, 153 * len(page)), "#18222a")
        draw = ImageDraw.Draw(sheet)
        for y, name in enumerate(page):
            candidates = by_class[name]
            for x, row in enumerate(candidates[:5]):
                with Image.open(root / row["output"]) as source:
                    image = source.convert("RGB")
                image.thumbnail((148, 125), Image.Resampling.LANCZOS)
                left, top, right, bottom = map(float, row["box"].split())
                px, py = x * 156, y * 153
                draw.rectangle((px, py, px + 148, py + 125), fill="#26353c")
                sheet.paste(image, (px, py))
                draw.rectangle((px + left * image.width, py + top * image.height,
                                px + right * image.width, py + bottom * image.height), outline="#43ff9d", width=2)
            support = Counter(row["split"] for row in candidates)
            draw.text((5, y * 153 + 128), f"{name} | train={support['train']} valid={support['valid']} test={support['test']}", fill="white")
        sheet.save(output / f"{prefix}_{start // 6 + 1:02d}.jpg", quality=90)


def propose(root, output, weights, limit, focus=None, include_test=False):
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO
    import torch

    torch.set_num_threads(6)
    cv2.setNumThreads(1)
    model = YOLO(str(weights.resolve(strict=True)), task="detect")
    output.mkdir(parents=True, exist_ok=False)
    candidates, counts = load_candidates(root, limit, focus, include_test)
    print(f"Screening {len(candidates):,} original images", flush=True)
    accepted = []
    for start in range(0, len(candidates), 24):
        entries, photos = [], []
        for row in candidates[start:start + 24]:
            try:
                with Image.open(root / row["output"]) as source:
                    if source.getexif().get(274, 1) != 1:
                        raise ValueError("EXIF orientation")
                    image = source.convert("RGB")
                image.thumbnail((256, 256), Image.Resampling.BILINEAR)
                bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
            except (OSError, ValueError):
                counts[row["source"], "unreadable or orientation mismatch"] += 1
                continue
            entries.append(row)
            photos.append(bgr)
        if not photos:
            continue
        results = model.predict(photos + [cv2.flip(im, 1) for im in photos], imgsz=192,
                                conf=.18, iou=.6, max_det=4, device="cpu", rect=False, verbose=False)
        for row, image, one, mirrored in zip(entries, photos, results, results[len(photos):]):
            first, second = single_detection(one), single_detection(mirrored)
            if first is not None and second is not None:
                width = image.shape[1]
                second[[0, 2]] = width - second[[2, 0]]
                if iou(first, second) >= .73:
                    try:
                        box = refine(image, (first + second) / 2)
                    except cv2.error:
                        box = None
                    if box is not None:
                        row["box"] = " ".join(f"{v:.8f}" for v in box)
                        accepted.append(row)
                        counts[row["source"], "accepted proposal"] += 1
                        continue
            counts[row["source"], "no stable isolated leaf box"] += 1
        if (start // 24 + 1) % 25 == 0:
            print(f"Screened {min(start + 24, len(candidates)):,}; {len(accepted):,} proposals", flush=True)
    with (output / "proposals.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = list(candidates[0]) + ["box"] if "box" not in candidates[0] else list(candidates[0])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(accepted)
    (output / "screening.json").write_text(json.dumps([
        {"source": source, "reason": reason, "images": count}
        for (source, reason), count in sorted(counts.items())
    ], indent=2) + "\n", encoding="utf-8")
    write_sheets(root, output, accepted)
    if include_test:
        write_sheets(root, output, [r for r in accepted if r["split"] == "test"], "test_review")
    print(f"Saved {len(accepted):,} proposals for visual review", flush=True)


def assemble(root, output, baseline, reviewed, approved, checked_test=None, new_train_cap=None):
    output.mkdir(parents=True, exist_ok=False)
    base_yaml = yaml.safe_load((baseline / "dataset.yaml").read_text(encoding="utf-8"))
    labels = list(base_yaml["names"].values())
    with (baseline / "manifest.csv").open(encoding="utf-8", newline="") as f:
        base_rows = list(csv.DictReader(f))
    with reviewed.open(encoding="utf-8-sig", newline="") as f:
        proposed = [r for r in csv.DictReader(f) if r["class_name"] in approved]
    known = []
    for row in base_rows:
        sample = Sample("baseline", baseline / row["dataset_image"], row["capture_group"], row["split"],
                        [(name,) for name in row["classes"].split("|")])
        inspect_image(sample)
        known.append(sample)
    pseudo = []
    rejected_annotations = 0
    available_classes = set(approved.values())
    for row in proposed:
        path = root / row["output"]
        left, top, right, bottom = map(float, row["box"].split())
        target = corner_box(approved[row["class_name"]], left, top, right, bottom)
        if row["annotation"]:
            centers = [
                tuple(map(float, line.split()[1:3]))
                for line in (root / row["annotation"]).read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            hits = sum(left <= x <= right and top <= y <= bottom for x, y in centers)
            if not hits or hits * 2 < len(centers):
                rejected_annotations += 1
                continue
        split = "test" if row["split"] == "test" else SPLITS[row["split"]]
        sample = Sample(row["source"], path, row["group"], split, [target])
        try:
            inspect_image(sample)
        except (OSError, ValueError):
            continue
        if sample.digest != row["sha256"]:
            raise ValueError(f"Combined image differs from its manifest: {path}")
        pseudo.append(sample)
    exclusions = []
    if checked_test:
        pseudo.sort(key=lambda sample: sample.digest not in checked_test)
    has_disease_test = any(sample.split == "test" for sample in pseudo)
    retained = deduplicate(known + pseudo, exclusions, perceptual_distance=5 if has_disease_test else 3,
                           gradient_distance=9 if has_disease_test else 7)
    groups = {sample.group for sample in known}
    unique_pseudo = []
    retained.sort(key=lambda sample: {"train": 0, "val": 1, "test": 2, "field": 3}[sample.split],
                  reverse=True)
    for sample in retained:
        if sample.source != "baseline" and groups.isdisjoint(sample.capture_aliases):
            unique_pseudo.append(sample)
            groups.update(sample.capture_aliases)
    counts = Counter((next(iter(sample.classes)), sample.split) for sample in unique_pseudo)
    supports = {c for c in available_classes if counts[c, "train"] >= 12 and counts[c, "val"] >= 3}
    labels.extend(sorted(supports))
    if not supports:
        raise ValueError("No reviewed additional class has enough distinct train and validation examples.")
    for split in ("train", "val", "test", "field", "disease_test"):
        for folder in ("images", "labels"):
            (output / folder / split).mkdir(parents=True)
    for row in base_rows:
        path = Path(row["dataset_image"])
        shutil.copyfile(baseline / path, output / path)
        label = Path("labels") / path.parent.name / f"{path.stem}.txt"
        shutil.copyfile(baseline / label, output / label)
    ids = {label: index for index, label in enumerate(labels)}
    validation_images, disease_test_images, checked_images = [], [], []
    random.Random(42).shuffle(unique_pseudo)
    kept = Counter()
    for sample in unique_pseudo:
        name, *coordinates = sample.boxes[0]
        if name not in supports:
            continue
        if sample.split == "train" and new_train_cap is not None and kept[name, "train"] >= new_train_cap:
            continue
        kept[name, sample.split] += 1
        key = sample.digest[:24]
        split = "disease_test" if sample.split == "test" else sample.split
        img = Path("images") / split / (key + sample.path.suffix.lower())
        shutil.copyfile(sample.path, output / img)
        if sample.split == "val":
            validation_images.append((output / img).resolve().as_posix())
        if split == "disease_test":
            disease_test_images.append((output / img).resolve().as_posix())
            if checked_test and sample.digest in checked_test:
                checked_images.append(disease_test_images[-1])
        (output / "labels" / split / f"{key}.txt").write_text(
            f"{ids[name]} " + " ".join(f"{coord:.8f}" for coord in coordinates) + "\n", encoding="utf-8")
        base_rows.append(dict(split=split, dataset=sample.source + "_pseudo", source_path=str(sample.path),
                              leaf_mask="", dataset_image=img.as_posix(), sha256=sample.digest,
                              pixel_sha256=sample.pixels, capture_group=sample.group, classes=name, box_count=1))
    with (output / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(base_rows[0]))
        writer.writeheader()
        writer.writerows(base_rows)
    data = {**base_yaml, "path": output.resolve().as_posix(), "names": dict(enumerate(labels))}
    (output / "dataset.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    (output / "field_dataset.yaml").write_text(yaml.safe_dump({**data, "test": "images/field"}), encoding="utf-8")
    (output / "pseudo_validation.txt").write_text("\n".join(validation_images) + "\n", encoding="utf-8")
    (output / "pseudo_validation.yaml").write_text(
        yaml.safe_dump({**data, "test": "pseudo_validation.txt"}), encoding="utf-8"
    )
    if disease_test_images:
        (output / "disease_test.yaml").write_text(
            yaml.safe_dump({**data, "test": "images/disease_test"}, sort_keys=False), encoding="utf-8"
        )
    if checked_images:
        (output / "reviewed_disease_test.txt").write_text("\n".join(checked_images) + "\n", encoding="utf-8")
        (output / "reviewed_disease_test.yaml").write_text(
            yaml.safe_dump({**data, "test": "reviewed_disease_test.txt"}, sort_keys=False), encoding="utf-8"
        )
    audit = {
        "baseline": str(baseline), "proposals": str(reviewed), "reviewed_class_mapping": approved,
        "pseudo_support": {name: {"train": kept[name, "train"], "val": kept[name, "val"],
                                  "disease_test": kept[name, "test"]} for name in sorted(supports)},
        "new_train_cap_per_class": new_train_cap,
        "below_minimum_support": sorted(available_classes - supports), "counts": dict(Counter(r["split"] for r in base_rows)),
        "near_copy_or_conflict_exclusions": len(exclusions),
        "annotation_centers_outside_leaf_exclusions": rejected_annotations,
        "visually_checked_disease_test_images": len(checked_images),
        "test_provenance": "Baseline tests preserved; any disease_test images use weak automatic boxes on the original test split.",
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["propose", "assemble"])
    parser.add_argument("--root", type=Path, default=Path("artifacts/crop-datasets"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=Path("artifacts/model/detector/plant_yolo26s/weights/best.pt"))
    parser.add_argument("--baseline", type=Path, default=Path("artifacts/detection-dataset-v2"))
    parser.add_argument("--reviewed", type=Path)
    parser.add_argument("--approved", type=Path)
    parser.add_argument("--limit", type=int, default=280)
    parser.add_argument("--focus", type=Path)
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--checked-test", type=Path, help="SHA-256 values for separately reviewed test boxes")
    parser.add_argument("--new-train-cap", type=int)
    args = parser.parse_args()
    if args.mode == "propose":
        focus = json.loads(args.focus.read_text(encoding="utf-8")) if args.focus else None
        propose(args.root, args.output, args.weights, args.limit, focus, args.include_test)
    else:
        checks = set(args.checked_test.read_text(encoding="utf-8").split()) if args.checked_test else None
        assemble(args.root, args.output, args.baseline, args.reviewed,
                 json.loads(args.approved.read_text(encoding="utf-8")), checks, args.new_train_cap)
