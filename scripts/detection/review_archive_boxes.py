"""Second-pass screening for unresolved PlantVillage archive boxes."""
import argparse
import csv
import hashlib
import json
import os
import shutil
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import yaml
from PIL import Image

from scripts.detection.auto_box_crops import iou, single_detection
from scripts.detection.prepare_archive_detection import CAPTURE_ID, COLUMNS, model_boxes
from scripts.prepare_detection_data import corner_box, mask_box


def foreground_box(photo, threshold=24):
    """Find a leaf silhouette only when the image has a clear near-black background."""
    height, width = photo.shape[:2]
    dark = photo.max(axis=2) < threshold
    rim = np.concatenate((dark[0], dark[-1], dark[:, 0], dark[:, -1]))
    if rim.mean() < .50:
        return None
    object_mask = cv2.morphologyEx((~dark).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(object_mask)
    if count < 2:
        return None
    x, y, w, h, area = stats[1:][stats[1:, 4].argmax()]
    if not .04 <= area / (width * height) <= .82 or area < .90 * object_mask.sum():
        return None
    if not .20 <= area / (w * h) <= .94:
        return None
    return np.array([x / width, y / height, (x + w) / width, (y + h) / height])


def color_silhouette(lab, background, threshold):
    height, width = lab.shape[:2]
    difference = np.linalg.norm(lab[:, :, 1:].astype(np.float32) - background, axis=2)
    foreground = (difference > threshold).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, kernel)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_CLOSE, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(foreground)
    if count < 2:
        return None
    x, y, w, h, area = stats[1:][stats[1:, 4].argmax()]
    if not .07 <= area / (width * height) <= .78 or area < .90 * foreground.sum():
        return None
    if not .32 <= area / (w * h) <= .93 or w < .15 * width or h < .15 * height:
        return None
    return np.array([x / width, y / height, (x + w) / width, (y + h) / height])


def non_model_boxes(photos):
    for photo in photos:
        dark_15 = foreground_box(photo, threshold=15)
        dark_28 = foreground_box(photo, threshold=28)
        if dark_15 is not None and dark_28 is not None and iou(dark_15, dark_28) >= .92:
            yield dark_15, "opencv_dark_outline", "", dark_15
            continue

        lab = cv2.cvtColor(photo, cv2.COLOR_BGR2LAB)
        rim = np.concatenate((lab[0], lab[-1], lab[:, 0], lab[:, -1]))[:, 1:].astype(np.float32)
        background = np.median(rim, axis=0)
        if np.linalg.norm(background - 128) > 12 or (np.linalg.norm(rim - background, axis=1) <= 8).mean() < .65:
            yield None, "", "background chroma is variable or not neutral", None
            continue
        shallow = color_silhouette(lab, background, 12)
        deep = color_silhouette(lab, background, 18)
        if shallow is not None and deep is not None and iou(shallow, deep) >= .88:
            yield shallow, "opencv_color_outline", "", shallow
        else:
            yield None, "", "no single stable outline across color thresholds", shallow


def colored_background_box(photo, threshold):
    """Isolate a leaf against a connected blue or purple background."""
    height, width = photo.shape[:2]
    blue, green, red = cv2.split(photo.astype(np.int16))
    background = ((blue - green >= threshold) & (blue - red >= threshold // 2)).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    background = cv2.morphologyEx(background, cv2.MORPH_CLOSE, kernel)
    _, components = cv2.connectedComponents(background)
    border = set(np.concatenate((components[0, :], components[-1, :],
                                 components[:, 0], components[:, -1]))) - {0}
    backdrop = np.isin(components, list(border))
    edges = (backdrop[0], backdrop[-1], backdrop[:, 0], backdrop[:, -1])
    if not .07 <= backdrop.mean() <= .72 or max(edge.mean() for edge in edges) < .30:
        return None
    foreground = cv2.morphologyEx((~backdrop).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(foreground)
    if count < 2:
        return None
    x, y, w, h, area = stats[1:][stats[1:, 4].argmax()]
    if area < .90 * foreground.sum() or area / (w * h) < .30:
        return None
    tissue = (green > red + 3) & (green > blue + 3) & (~backdrop)
    tissue = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    if tissue.sum() < max(.15*height*width, .30*area):
        return None
    tx, ty, tw, th = cv2.boundingRect(tissue)
    box = np.array([x, y, x + w, y + h], dtype=float)
    if iou(box, np.array([tx, ty, tx + tw, ty + th], dtype=float)) < .75:
        return None
    if w >= .995 * width and h >= .995 * height:
        return None
    return box / [width, height, width, height]


def colored_background_boxes(photos):
    for photo in photos:
        loose = colored_background_box(photo, threshold=10)
        strict = colored_background_box(photo, threshold=17)
        if loose is not None and strict is not None and iou(loose, strict) >= .92:
            yield loose, "opencv_colored_background", "", loose
        else:
            yield None, "", "no stable leaf outline against a blue or purple background", loose


def full_frame_boxes(photos):
    """Accept only strongly leaf-colored close-ups without visible background at the edge."""
    for photo in photos:
        blue, green, red = cv2.split(cv2.resize(photo, (128, 128), interpolation=cv2.INTER_AREA).astype(np.int16))
        tissue = (green >= 35) & (green - red >= 4) & (green - blue >= 7)
        edges = (tissue[:6, :], tissue[-6:, :], tissue[:, :6], tissue[:, -6:])
        tiles = tissue.reshape(4, 32, 4, 32).mean(axis=(1, 3))
        low, high = np.percentile(green, [5, 95])
        if tissue.mean() >= .97 and min(edge.mean() for edge in edges) >= .97 and tiles.min() >= .90 and high - low >= 14:
            yield (0., 0., 1., 1.), "full_frame_leaf", "", (0., 0., 1., 1.)
        else:
            yield None, "", "leaf tissue does not consistently cover the entire frame", None


def registered_mask_results(data_root, signatures, samples, photos):
    for sample, photo in zip(samples, photos, strict=True):
        row, source, digest = sample
        original = data_root / "raw" / "color" / source.parent.name / source.name
        mask = data_root / "raw" / "segmented" / source.parent.name / (source.stem + "_final_masked.jpg")
        if not (original.is_file() and mask.is_file()):
            yield None, "", "no registered mask pair for this filename", None
            continue

        def verified_bytes(path):
            content = path.read_bytes()
            key = path.relative_to(data_root).as_posix().casefold()
            if signatures.get(key) != (len(content), zlib.crc32(content)):
                raise ValueError("original image or mask differs from data.zip")
            return content

        try:
            if hashlib.sha256(verified_bytes(original)).hexdigest() != digest:
                raise ValueError("archive image differs from the registered original")
            rgb = Image.fromarray(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB))
            _, x, y, width, height = mask_box(rgb, verified_bytes(mask), row["classes"])
        except (OSError, ValueError) as error:
            yield None, "", str(error), None
            continue
        box = (x - width / 2, y - height / 2, x + width / 2, y + height / 2)
        yield box, "registered_mask", "", box


def check_boxes(primary, companion, photos, args):
    candidates = list(model_boxes(primary, photos, args))
    results = companion.predict(photos, imgsz=min(args.imgsz, 256), conf=.18, iou=.6,
                                max_det=4, agnostic_nms=True, device=args.device, rect=False, verbose=False)
    for photo, proposed, result in zip(photos, candidates, results):
        matched = single_detection(result)
        if matched is not None:
            height, width = photo.shape[:2]
            matched = matched / [width, height, width, height]
        draft = proposed if proposed is not None else matched
        silhouette = foreground_box(photo)
        if silhouette is not None and (
            (proposed is not None and iou(proposed, silhouette) >= .74)
            or (matched is not None and iou(matched, silhouette) >= .76)
        ):
            yield silhouette, "review_silhouette", "", draft
        elif proposed is not None and matched is not None and iou(proposed, matched) >= .80:
            yield (proposed + matched) / 2, "review_consensus", "", draft
        else:
            yield None, "", "detector or silhouette agreement below threshold", draft


def process(args):
    dataset = args.dataset.resolve(strict=True)
    archive = args.archive.resolve(strict=True)
    review_key = "second_review"
    if args.colored_background:
        review_key = "colored_background_review"
    elif args.full_frame:
        review_key = "full_frame_review"
    elif args.no_model:
        review_key = "registered_mask_review" if args.match_masks else "image_processing_review"
    report = dataset / f"{review_key}.csv"
    if report.exists():
        raise FileExistsError(report)
    config = yaml.safe_load((dataset / "dataset.yaml").read_text(encoding="utf-8"))
    ids = {name: index for index, name in config["names"].items()}
    audit_path = dataset / "audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    review_path = dataset / "review.csv"
    with review_path.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    pending_paths = {row["source_path"] for row in rows}
    if len(pending_paths) != len(rows):
        raise ValueError("Review queue contains duplicate source paths.")
    manual = {}
    if args.reviewed_csv is not None:
        with args.reviewed_csv.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                path = row["source_path"]
                if path not in pending_paths or path in manual:
                    raise ValueError(f"Manual box must reference a unique pending image: {path}")
                left, top, right, bottom = (float(row[key]) for key in ("left", "top", "right", "bottom"))
                if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
                    raise ValueError(f"Invalid manually reviewed box: {path}")
                manual[path] = (left, top, right, bottom)

    if not args.no_model:
        os.environ["YOLO_OFFLINE"] = "true"
        os.environ["YOLO_AUTOINSTALL"] = "false"
        from ultralytics import YOLO

        primary = YOLO(str(args.primary.resolve(strict=True)), task="detect")
        companion = YOLO(str(args.companion.resolve(strict=True)), task="detect")
    if args.match_masks:
        data_root = archive.parent / "data"
        with ZipFile(archive.parent / "data.zip") as source:
            signatures = {item.filename.casefold(): (item.file_size, item.CRC)
                          for item in source.infolist() if not item.is_dir()}
    cv2.setNumThreads(1)
    print(f"{review_key}: {len(rows):,} images", flush=True)
    accepted, pending = [], []
    by_split = defaultdict(Counter)
    staging = report.with_suffix(".part")
    with staging.open("x", encoding="utf-8", newline="") as file:
        decisions = csv.DictWriter(file, fieldnames=[
            "split", "source_path", "classes", "first_reason", "decision", "reason", "draft_xyxy",
        ])
        decisions.writeheader()

        def record(row, source, digest, result):
            split, label = row["split"], row["classes"]
            box, provenance, reason, draft = result
            if box is not None:
                try:
                    if provenance == "full_frame_leaf":
                        coords = (.5, .5, 1., 1.)
                    elif provenance in {"opencv_colored_background", "reviewed_outline"}:
                        left, top, right, bottom = box
                        coords = ((left+right)/2, (top+bottom)/2, right-left, bottom-top)
                    else:
                        _, *coords = corner_box(label, *box)
                except ValueError as error:
                    reason = str(error)
                    box = None
            if box is None:
                pending.append({**row, "reason": reason})
                by_split[split]["review"] += 1
            else:
                stamp = hashlib.sha256(str(source.relative_to(archive)).encode()).hexdigest()[:24]
                if args.colored_background:
                    prefix = "outline"
                elif args.full_frame:
                    prefix = "full"
                else:
                    prefix = "mask" if args.match_masks else ("opencv" if args.no_model else "second")
                image = Path("images") / split / f"{prefix}-{stamp}{source.suffix.lower()}"
                id_match = CAPTURE_ID.match(source.name)
                label_file = dataset / "labels" / split / image.with_suffix(".txt").name
                mask_path = ""
                if args.match_masks:
                    mask_path = data_root / "raw" / "segmented" / source.parent.name / (source.stem + "_final_masked.jpg")
                accepted.append((dict(
                    split=split, dataset="plantvillage_archive", source_path=source, leaf_mask=mask_path,
                    dataset_image=image.as_posix(), sha256=digest, pixel_sha256="",
                    capture_group=id_match[1].lower() if id_match else digest,
                    classes=label, box_count=1, box_source=provenance,
                    xyxy=" ".join(f"{value:.8f}" for value in box),
                ), label_file, coords))
                by_split[split][provenance] += 1
            decisions.writerow(dict(
                split=split, source_path=source, classes=label, first_reason=row["reason"],
                decision=provenance if box is not None else "review",
                reason=reason if box is None else "",
                draft_xyxy="" if draft is None else " ".join(f"{value:.8f}" for value in draft),
            ))

        for start in range(0, len(rows), args.batch):
            photos, samples = [], []
            for row in rows[start:start + args.batch]:
                source = Path(row["source_path"]).resolve(strict=True)
                if not source.is_relative_to(archive):
                    raise ValueError(f"Source outside archive: {source}")
                if args.match_masks:
                    mask = data_root / "raw" / "segmented" / source.parent.name / (source.stem + "_final_masked.jpg")
                    if not mask.is_file():
                        record(row, source, "", (None, "", "no registered mask pair for this filename", None))
                        continue
                content = source.read_bytes()
                digest = hashlib.sha256(content).hexdigest()
                photo = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
                if photo is None or row["classes"] not in ids:
                    reason = "unreadable image" if photo is None else "missing class assignment"
                    record(row, source, digest, (None, "", reason, None))
                    continue
                reviewed = manual.get(row["source_path"])
                if reviewed is not None:
                    record(row, source, digest, (reviewed, "reviewed_outline", "", reviewed))
                    continue
                photos.append(photo)
                samples.append((row, source, digest))
            if samples:
                if args.colored_background:
                    results = colored_background_boxes(photos)
                elif args.full_frame:
                    results = full_frame_boxes(photos)
                elif args.match_masks:
                    results = registered_mask_results(data_root, signatures, samples, photos)
                elif args.no_model:
                    results = non_model_boxes(photos)
                else:
                    results = check_boxes(primary, companion, photos, args)
                for sample, result in zip(samples, results, strict=True):
                    record(*sample, result)
            end = min(start + args.batch, len(rows))
            if (start // args.batch + 1) % 32 == 0 or end == len(rows):
                file.flush()
                print(f"{end:,}/{len(rows):,} checked, {len(accepted):,} accepted", flush=True)

    if len(accepted) + len(pending) != len(rows):
        raise RuntimeError("Second-review counts do not match the queue.")
    manifest_path = dataset / "manifest.csv"
    manifest_stage = manifest_path.with_suffix(".second-stage")
    review_stage = review_path.with_suffix(".second-stage")
    audit_stage = audit_path.with_suffix(".second-stage")
    with manifest_path.open(encoding="utf-8", newline="") as file:
        existing = list(csv.DictReader(file))
    if set(str(row["source_path"]) for row, _, _ in accepted) & {row["source_path"] for row in existing}:
        raise ValueError("A new annotation overlaps an already recorded source path.")
    if any((dataset / row["dataset_image"]).exists() or label.exists() for row, label, _ in accepted):
        raise FileExistsError("Second-review image or label files already exist.")
    for row, label_file, coords in accepted:
        target = dataset / row["dataset_image"]
        try:
            os.link(row["source_path"], target)
        except OSError:
            shutil.copyfile(row["source_path"], target)
        label_file.write_text(
            f"{ids[row['classes']]} " + " ".join(f"{value:.8f}" for value in coords) + "\n", encoding="utf-8"
        )
        split, name = row["split"], row["classes"]
        audit["source_and_split_counts"]["plantvillage_archive"][split] += 1
        audit["class_split_counts"][name][split] += 1
        audit["annotation_counts"][split]["review"] -= 1
        kind = row["box_source"]
        audit["annotation_counts"][split][kind] = audit["annotation_counts"][split].get(kind, 0) + 1

    if args.colored_background:
        audit["box_provenance"]["opencv_colored_background"] = (
            "Stable leaf outline from two thresholds for a connected blue or purple background"
        )
        method = {"method": "Blue/purple background separation and connected components; no trained models"}
    elif args.full_frame:
        audit["box_provenance"]["full_frame_leaf"] = (
            "Tight full-image box for a clipped leaf: green tissue covers the image, each edge and corner tiles"
        )
        method = {"method": "Whole-frame coverage checks and leaf color thresholds; no trained models"}
    elif args.match_masks:
        audit["box_provenance"]["registered_mask"] = (
            "Archive image matches original bytes; mask verified against data.zip and original pixels"
        )
        method = {"method": "Registered source masks; no trained models"}
    elif args.no_model:
        audit["box_provenance"].update(
            opencv_dark_outline="Single foreground component on a dark background; box IoU >= 0.92 at both thresholds",
            opencv_color_outline="Single foreground component on a neutral background; box IoU >= 0.88 at both LAB color thresholds",
        )
        method = {"method": "OpenCV thresholding and connected components; no trained models"}
    else:
        audit["box_provenance"].update(
            review_consensus="Second pass: IoU >= 0.80 between checkpoints; primary box also agrees after flipping",
            review_silhouette="Second pass: near-black background silhouette confirmed by detector box overlap",
        )
        method = {"checkpoints": [str(args.primary.resolve()), str(args.companion.resolve())]}
    if manual:
        audit["box_provenance"]["reviewed_outline"] = "Box drawn after visual inspection of the source image"
        method["manual_boxes"] = str(args.reviewed_csv.resolve())
    audit[review_key] = {
        "screened": len(rows), "accepted": len(accepted), "remaining": len(pending),
        **method, "by_split": dict(by_split),
    }
    captures = defaultdict(set)
    for row in [*existing, *(row for row, _, _ in accepted)]:
        if row["capture_group"]:
            captures[row["capture_group"]].add(row["split"])
    audit["shared_capture_groups"] = sum(len(splits) > 1 for splits in captures.values())
    with manifest_stage.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(existing)
        writer.writerows(row for row, _, _ in accepted)
    with review_stage.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["split", "source_path", "classes", "reason"])
        writer.writeheader()
        writer.writerows(pending)
    audit_stage.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    manifest_stage.replace(manifest_path)
    review_stage.replace(review_path)
    audit_stage.replace(audit_path)
    staging.replace(report)
    print(json.dumps(audit[review_key], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--primary", type=Path)
    parser.add_argument("--companion", type=Path)
    parser.add_argument("--no-model", action="store_true", help="Use image processing only")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--match-masks", action="store_true", help="Match registered source masks in --no-model mode")
    mode.add_argument("--full-frame", action="store_true", help="Box the full frame only for leaf-filled close-ups")
    mode.add_argument("--colored-background", action="store_true", help="Isolate leaves against a uniform blue or purple background")
    parser.add_argument("--reviewed-csv", type=Path, help="Optional normalized boxes for manually reviewed pending images")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=48)
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    if (args.match_masks or args.full_frame or args.colored_background) and not args.no_model:
        parser.error("Image-processing modes require --no-model.")
    if not args.no_model and (args.primary is None or args.companion is None):
        parser.error("Provide both checkpoints, or use --no-model.")
    process(args)
