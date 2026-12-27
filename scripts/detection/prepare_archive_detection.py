"""Prepare YOLO boxes for the original PlantVillage archive splits."""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from plant_expert.data.crop_labels import PV_MAP
from scripts.detection.auto_box_crops import iou, single_detection, write_sheets
from scripts.prepare_detection_data import IMAGE_TYPES, corner_box, normalize_name

ARCHIVE_FOLDER = "New Plant Diseases Dataset(Augmented)"
CAPTURE_ID = re.compile(r"^([0-9a-f-]{36})___", re.IGNORECASE)
COLUMNS = [
    "split", "dataset", "source_path", "leaf_mask", "dataset_image", "sha256",
    "pixel_sha256", "capture_group", "classes", "box_count", "box_source", "xyxy",
]


def class_name(folder):
    if folder in PV_MAP:
        return "tomato_" + PV_MAP[folder].casefold()
    return normalize_name(folder)


def source_images(root):
    images = root / ARCHIVE_FOLDER / ARCHIVE_FOLDER
    paths = {"train": images / "train", "val": images / "valid", "test": root / "test"}
    groups = {}
    for split, folder in paths.items():
        files = sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_TYPES)
        if not files:
            raise ValueError(f"No {split} images in {folder}")
        groups[split] = files
    return groups


def mask_labels(dataset):
    with (dataset / "manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        records = {}
        for row in csv.DictReader(file):
            if not row["leaf_mask"] or int(row["box_count"]) != 1:
                continue
            image_path = Path(row["dataset_image"])
            label = dataset / "labels" / row["split"] / image_path.with_suffix(".txt").name
            _, x, y, width, height = map(float, label.read_text(encoding="utf-8").split())
            records[row["sha256"]] = (
                row["classes"], row["leaf_mask"],
                (x - width / 2, y - height / 2, x + width / 2, y + height / 2),
            )
    return records


def reviewed_labels(archive, path):
    if path is None:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        boxes = {}
        for row in csv.DictReader(file):
            image = (archive / row["test_image"]).resolve(strict=True)
            if not image.is_relative_to((archive / "test").resolve()):
                raise ValueError(f"Reviewed image is outside the test folder: {image}")
            coords = tuple(float(row[key]) for key in ("left", "top", "right", "bottom"))
            left, top, right, bottom = coords
            if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                raise ValueError(f"Invalid reviewed box: {image}")
            boxes[hashlib.sha256(image.read_bytes()).hexdigest()] = coords
        return boxes


def model_boxes(model, photos, args):
    flipped = [cv2.flip(image, 1) for image in photos]
    outputs = model.predict(photos + flipped, imgsz=args.imgsz, conf=.18, iou=.6,
                            max_det=4, agnostic_nms=True, device=args.device, rect=False, verbose=False)
    for photo, original, mirrored in zip(photos, outputs, outputs[len(photos):]):
        first, second = single_detection(original), single_detection(mirrored)
        if first is None or second is None:
            yield None
            continue
        height, width = photo.shape[:2]
        second[[0, 2]] = width - second[[2, 0]]
        if iou(first, second) < .73:
            yield None
            continue
        box = ((first + second) / 2) / [width, height, width, height]
        yield box.clip(0, 1)


def prepare(args):
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    splits = source_images(args.archive)
    masks = mask_labels(args.mask_dataset)
    reviewed = reviewed_labels(args.archive, args.reviewed_boxes)
    seed_names = yaml.safe_load((args.mask_dataset / "dataset.yaml").read_text(encoding="utf-8"))["names"]
    names = list(seed_names.values())
    source_classes = {class_name(path.parent.name) for split in ("train", "val") for path in splits[split]}
    names.extend(sorted(source_classes - set(names)))
    ids = {name: index for index, name in enumerate(names)}

    args.output.mkdir(parents=True, exist_ok=False)
    for split in splits:
        for kind in ("images", "labels"):
            (args.output / kind / split).mkdir(parents=True)
    model = YOLO(str(args.weights.resolve(strict=True)), task="detect")
    cv2.setNumThreads(1)

    image_splits = defaultdict(set)
    capture_splits = defaultdict(set)
    labels_by_digest = {}
    written_by_digest = {}
    totals = Counter()
    class_counts = Counter()
    examples = defaultdict(list)
    with (args.output / "manifest.csv").open("w", encoding="utf-8", newline="") as accepted_file, (
        args.output / "review.csv"
    ).open("w", encoding="utf-8", newline="") as review_file:
        manifest = csv.DictWriter(accepted_file, fieldnames=COLUMNS)
        reviews = csv.DictWriter(review_file, fieldnames=["split", "source_path", "classes", "reason"])
        manifest.writeheader()
        reviews.writeheader()

        def record(split, index, source, name, checksum, group, box, provenance, mask=""):
            try:
                if provenance == "reviewed_box":
                    left, top, right, bottom = box
                    coords = ((left + right) / 2, (top + bottom) / 2, right - left, bottom - top)
                else:
                    _, *coords = corner_box(name, *box)
            except ValueError as error:
                reviews.writerow(dict(split=split, source_path=source, classes=name, reason=str(error)))
                totals[split, "review"] += 1
                return
            relative = Path("images") / split / f"{index:06d}{source.suffix.lower()}"
            target = args.output / relative
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
            annotation = args.output / "labels" / split / relative.with_suffix(".txt").name
            annotation.write_text(
                f"{ids[name]} " + " ".join(f"{coord:.8f}" for coord in coords) + "\n", encoding="utf-8"
            )
            xyxy = " ".join(f"{coord:.8f}" for coord in box)
            manifest.writerow(dict(
                split=split, dataset="plantvillage_archive", source_path=source, leaf_mask=mask,
                dataset_image=relative.as_posix(), sha256=checksum, pixel_sha256="", capture_group=group,
                classes=name, box_count=1, box_source=provenance, xyxy=xyxy,
            ))
            if len(examples[split, name]) < 5:
                examples[split, name].append(dict(
                    split=split, output=relative.as_posix(), class_name=name, box=xyxy
                ))
            totals[split, provenance] += 1
            class_counts[name, split] += 1
            written_by_digest[checksum] = (name, group, box, provenance, mask)

        for split, sources in splits.items():
            print(f"{split}: processing {len(sources):,} images", flush=True)
            for start in range(0, len(sources), args.batch):
                pending, photos = [], []
                for index, source in enumerate(sources[start:start + args.batch], start=1 + start):
                    content = source.read_bytes()
                    checksum = hashlib.sha256(content).hexdigest()
                    image_splits[checksum].add(split)
                    match = CAPTURE_ID.match(source.name)
                    group = match[1].lower() if match else checksum
                    name = class_name(source.parent.name)
                    if split == "test":
                        origin = labels_by_digest.get(checksum)
                        if origin is None:
                            reviews.writerow(dict(split=split, source_path=source, classes="",
                                                  reason="no byte-identical labeled archive image"))
                            totals[split, "review"] += 1
                            continue
                        name, group = origin
                    else:
                        labels_by_digest.setdefault(checksum, (name, group))
                    capture_splits[group].add(split)
                    if checksum in reviewed:
                        record(split, index, source, name, checksum, group, reviewed[checksum], "reviewed_box")
                        continue
                    known = written_by_digest.get(checksum)
                    if known and known[0] == name:
                        _, _, box, provenance, mask = known
                        record(split, index, source, name, checksum, group, box, provenance, mask)
                        continue
                    known_mask = masks.get(checksum)
                    if known_mask and known_mask[0] == name:
                        _, mask, box = known_mask
                        record(split, index, source, name, checksum, group, box, "verified_mask", mask)
                        continue
                    image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is None:
                        reviews.writerow(dict(split=split, source_path=source, classes=name, reason="unreadable image"))
                        totals[split, "review"] += 1
                        continue
                    pending.append((split, index, source, name, checksum, group))
                    photos.append(image)

                if pending:
                    for row, box in zip(pending, model_boxes(model, photos, args)):
                        if box is not None:
                            record(*row, box, "pseudo_box")
                        else:
                            split_name, _, source, name, *_ = row
                            reviews.writerow(dict(split=split_name, source_path=source, classes=name,
                                                  reason="no stable single-leaf box in both views"))
                            totals[split_name, "review"] += 1
                processed = min(start + args.batch, len(sources))
                if (start // args.batch + 1) % 32 == 0 or processed == len(sources):
                    print(f"{split}: {processed:,}/{len(sources):,} screened, "
                          f"{totals[split, 'review']:,} need review", flush=True)
            accepted_file.flush()
            review_file.flush()

    counts = {split: {status: totals[split, status] for status in ("verified_mask", "pseudo_box", "reviewed_box", "review")}
              for split in splits}
    audit = {
        "source_and_split_counts": {"plantvillage_archive": {
            split: sum(counts[split][status] for status in ("verified_mask", "pseudo_box", "reviewed_box"))
            for split in splits
        }},
        "class_split_counts": {name: {split: class_counts[name, split] for split in splits} for name in names},
        "annotation_counts": counts,
        "source_images": {split: len(files) for split, files in splits.items()},
        "class_sources": "train and val directory labels; test inherits the label only for byte-identical matches",
        "detector_checkpoint": str(args.weights.resolve()),
        "box_provenance": {
            "verified_mask": "Exact bytes match a previously verified PlantVillage mask box",
            "reviewed_box": "Box drawn from visual review of an archive test image and reused for exact duplicates",
            "pseudo_box": "One stable detector box in original and horizontally flipped views; IoU >= 0.73",
        },
        "split_policy": "Original folders kept. The validation and test labels and splits do not constitute independent ground truth.",
        "shared_capture_groups": sum(len(group) > 1 for group in capture_splits.values()),
        "test_images_also_in_validation": sum({"test", "val"} <= group for group in image_splits.values()),
    }
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    write_sheets(args.output, args.output, [row for rows in examples.values() for row in rows])
    if not all(audit["source_and_split_counts"]["plantvillage_archive"].values()):
        raise ValueError("At least one split has no usable labels; inspect review.csv")
    dataset_config = {"path": args.output.resolve().as_posix(),
                      **{split: f"images/{split}" for split in splits}, "names": dict(enumerate(names))}
    (args.output / "dataset.yaml").write_text(yaml.safe_dump(dataset_config, sort_keys=False), encoding="utf-8")
    print(json.dumps(counts, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--mask-dataset", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reviewed-boxes", type=Path, help="CSV of visually reviewed test boxes in normalized xyxy")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=192)
    parser.add_argument("--batch", type=int, default=48)
    arguments = parser.parse_args()
    if arguments.batch < 1:
        parser.error("--batch must be positive")
    prepare(arguments)
