"""Build an audited YOLO detection dataset from local crop archives and annotations."""

import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw

from plant_expert.data.crop_labels import PD_MAP, PV_MAP
from plant_expert.data.kg import CLASSES

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test")
ALL_SPLITS = (*SPLITS, "field")
PRIORITY = {name: i for i, name in enumerate(("", *ALL_SPLITS))}


@dataclass
class Sample:
    source: str
    path: Path
    group: str
    split: str
    boxes: list
    digest: str = ""
    pixels: str = ""
    fingerprints: tuple = ()
    mask: str = ""
    capture_aliases: set[str] = field(default_factory=set)

    def __post_init__(self):
        self.capture_aliases.add(self.group)

    @property
    def classes(self):
        return {box[0] for box in self.boxes}


def normalize_name(text):
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def corner_box(label, left, top, right, bottom):
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("invalid or out-of-frame box")
    width, height = right - left, bottom - top
    if width >= .95 and height >= .95:
        raise ValueError("full or near-full image box")
    return label, (left + right) / 2, (top + bottom) / 2, width, height


def read_reviewed_holdout(root, annotations):
    """Use explicitly reviewed whole-leaf boxes from the official PlantDoc test split."""
    boxes = defaultdict(list)
    with annotations.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            relative = Path(row["image"])
            if len(relative.parts) != 2 or relative.parts[0] not in PD_MAP or relative.name in (".", ".."):
                raise ValueError(f"Invalid PlantDoc test image: {relative}")
            label = "tomato_" + PD_MAP[relative.parts[0]].casefold()
            coords = [float(row[key]) for key in ("left", "top", "right", "bottom")]
            boxes[relative].append(corner_box(label, *coords))
    for relative, annotations in sorted(boxes.items()):
        yield Sample("plantdoc_reviewed", root / relative, f"plantdoc:{relative}", "field", annotations)


def mask_box(image, segmented, label):
    with Image.open(io.BytesIO(segmented)) as source:
        mask_rgb = np.asarray(source.convert("RGB"))
    original = np.asarray(image)
    if mask_rgb.shape != original.shape:
        raise ValueError("mask/image size mismatch")
    mask = (mask_rgb.max(axis=2) > 30).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8))
    _, components, stats, _ = cv2.connectedComponentsWithStats(mask)
    if len(stats) <= 1:
        raise ValueError("empty leaf mask")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = map(int, stats[largest])
    width, height = image.size
    if area < .04 * width * height or area > .9 * width * height or area < .88 * mask.sum():
        raise ValueError("ambiguous mask or leaf area")
    interior = cv2.erode((components == largest).astype(np.uint8), np.ones((5, 5), dtype=np.uint8)).astype(bool)
    if not interior.any() or np.median(np.abs(mask_rgb[interior].astype(int) - original[interior])) > 14:
        raise ValueError("mask not registered to original color pixels")
    # Screen masks that retain a patch of a larger visible blade.
    red, green, blue = original.astype(np.int16).transpose(2, 0, 1)
    green_tissue = (green >= .82 * red) & (green - blue >= 17) & (green >= 1.16 * blue)
    green_tissue[max(0, y - 3):y + h + 3, max(0, x - 3):x + w + 3] = False
    if green_tissue.sum() > max(.035 * width * height, .12 * area):
        raise ValueError("visible leaf tissue outside mask box")
    return corner_box(label, x / width, y / height, (x + w) / width, (y + h) / height)


def read_plantvillage(pictures, d_village, exclusions, *, archive_images=None):
    with ZipFile(pictures / "data.zip") as archive:
        signatures = {item.filename.casefold(): (item.file_size, item.CRC)
                      for item in archive.infolist() if not item.is_dir()}

    def verified_bytes(file):
        data = file.read_bytes()
        relative = file.relative_to(pictures / "data").as_posix().casefold()
        if signatures.get(relative) != (len(data), zlib.crc32(data)):
            raise ValueError("original image or mask differs from data.zip")
        return data

    color = pictures / "data/raw/color"
    folders = {
        folder.name: "tomato_" + PV_MAP[folder.name].casefold() if folder.name in PV_MAP
        else normalize_name(folder.name)
        for folder in sorted(color.iterdir()) if folder.is_dir() and "___" in folder.name
    }
    labels = {re.sub(r"[^a-z0-9]", "", folder.casefold()): name for folder, name in folders.items()}
    d_folders = {}
    if archive_images is None:
        d_folders = {
            labels[key]: folder
            for folder in d_village.iterdir() if folder.is_dir()
            if (key := re.sub(r"[^a-z0-9]", "", folder.name.casefold())) in labels
        }
    for folder_name, label in folders.items():
        folder = color / folder_name
        masks = pictures / "data/raw/segmented" / folder_name
        for file in sorted(folder.iterdir()):
            if file.suffix.lower() not in IMAGE_TYPES:
                continue
            segmented = masks / f"{file.stem}_final_masked.jpg"
            path = file
            try:
                raw = verified_bytes(file)
                if archive_images is not None:
                    matches = (split / folder_name / file.name for split in archive_images)
                    path = next((candidate for candidate in matches
                                 if candidate.is_file() and candidate.read_bytes() == raw), None)
                    if path is None:
                        exclusions.append(("plantvillage_archive", str(file), "no exact original in archive"))
                        continue
                elif label in d_folders:
                    alternate = d_folders[label] / file.name
                    if alternate.is_file() and alternate.read_bytes() == raw:
                        # Alternate storage roots reproducibly without retaining a second copy.
                        if hashlib.sha256(raw).digest()[0] % 2 == 0:
                            path = alternate
                        duplicate = file if path == alternate else alternate
                        exclusions.append(("plantvillage", str(duplicate), "identical alternate source copy"))
                with Image.open(io.BytesIO(raw)) as source:
                    if source.getexif().get(274, 1) != 1:
                        raise ValueError("unsupported EXIF orientation")
                    box = mask_box(source.convert("RGB"), verified_bytes(segmented), label)
            except (OSError, ValueError) as exc:
                exclusions.append(("plantvillage", str(file), f"invalid paired mask: {exc}"))
                continue
            capture = file.stem.split("___", 1)[-1].casefold()
            capture = re.sub(r"(?<=\d)\.\d+$|\s+copy(?:\s+\d+)?$", "", capture)
            if archive_images is not None:
                source = "plantvillage_archive"
            else:
                source = "plantvillage_pictures" if path == file else "plantvillage_d"
            yield Sample(source, path, f"plantvillage:{capture}", "", [box], mask=str(segmented))


def inspect_image(sample):
    content = sample.path.read_bytes()
    if sample.path.suffix.lower() in (".jpg", ".jpeg") and not content.endswith(b"\xff\xd9"):
        raise ValueError("JPEG lacks an end-of-image marker")
    with Image.open(io.BytesIO(content)) as source:
        if source.getexif().get(274, 1) != 1 or min(source.size) < 24:
            raise ValueError("unsupported EXIF orientation or tiny source")
        image = source.convert("RGB")
        sample.digest = hashlib.sha256(content).hexdigest()
        sample.pixels = hashlib.sha256(repr(image.size).encode() + image.tobytes()).hexdigest()
        thumb = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
    prints = []
    for frame in (thumb, cv2.resize(thumb[2:-2, 2:-2], (32, 32), interpolation=cv2.INTER_LINEAR)):
        for rotated in (np.rot90(frame, turns) for turns in range(4)):
            for view in (rotated, np.fliplr(rotated)):
                dct = cv2.dct(np.ascontiguousarray(view))[:8, :8].ravel()
                perceptual = int.from_bytes(np.packbits(dct > np.median(dct[1:])).tobytes(), "big")
                small = cv2.resize(view, (9, 8), interpolation=cv2.INTER_AREA)
                gradient = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
                prints.append((perceptual, gradient))
    sample.fingerprints = tuple(prints)


def read_combined_plantvillage(root, exclusions):
    with (root / "manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        rows = [r for r in csv.DictReader(file) if r["source"] == "plantvillage_data"]
    masks = {Path(r["origin"]).name.casefold(): r for r in rows if r["role"] == "related/segmented"}
    for row in rows:
        if row["role"] != "images" or row["status"] != "copied":
            continue
        split = {"train": "train", "valid": "val", "test": "test"}.get(row["split"])
        if not split:
            continue
        path = root / row["output"]
        label = row["label"]
        label = "tomato_" + PV_MAP[label].casefold() if label in PV_MAP else normalize_name(label)
        mask_name = (Path(row["origin"]).stem + "_final_masked.jpg").casefold()
        try:
            mask = masks[mask_name]
            if mask["split"] != row["split"]:
                raise ValueError("paired mask belongs to a different split")
            mask_path = root / mask["output"]
            raw, segmented = path.read_bytes(), mask_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha256"] or (
                hashlib.sha256(segmented).hexdigest() != mask["sha256"]
            ):
                raise ValueError("combined image or mask differs from its manifest")
            with Image.open(io.BytesIO(raw)) as image:
                box = mask_box(image.convert("RGB"), segmented, label)
        except (OSError, ValueError, KeyError) as exc:
            exclusions.append(("plantvillage_combined", str(path), f"invalid paired mask: {exc}"))
            continue
        yield Sample("plantvillage_combined", path, row["group"], split, [box], mask=str(mask_path))


def deduplicate(samples, exclusions, *, perceptual_distance=3, gradient_distance=7):
    parents = list(range(len(samples)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(a, b):
        parents[root(b)] = root(a)

    exact = {}
    bands = defaultdict(list)
    count = perceptual_distance + 1
    segments = [(64 * b // count, 64 * (b + 1) // count) for b in range(count)]

    def band_keys(value):
        return ((i, (value >> start) & ((1 << (end - start)) - 1))
                for i, (start, end) in enumerate(segments))

    for index, sample in enumerate(samples):
        if sample.pixels in exact:
            union(index, exact[sample.pixels])
            continue
        exact[sample.pixels] = index
        # One more band than possible bit differences guarantees a shared band.
        for perceptual, gradient in (sample.fingerprints[0], sample.fingerprints[8]):
            candidates = set()
            for key in band_keys(perceptual):
                candidates.update(bands[key])
            for other, p, d in candidates:
                if (p ^ perceptual).bit_count() <= perceptual_distance and (d ^ gradient).bit_count() <= gradient_distance:
                    union(index, other)
        for p, d in set(sample.fingerprints):
            for key in band_keys(p):
                bands[key].append((index, p, d))

    duplicates = defaultdict(list)
    for index, sample in enumerate(samples):
        duplicates[root(index)].append(sample)
    kept = []
    for group in duplicates.values():
        variants = {frozenset(sample.classes) for sample in group}
        chosen = max(group, key=lambda item: PRIORITY[item.split])
        for sample in group:
            if len(variants) > 1:
                reason = "conflicting classes in an exact or near-copy group"
            elif sample is not chosen:
                reason = "exact or perceptual near-copy"
                # Preserve the capture-family relationship of a removed alias.
                chosen.capture_aliases.update(sample.capture_aliases)
            else:
                kept.append(sample)
                continue
            exclusions.append((sample.source, str(sample.path), reason))
    return kept


def assign_splits(samples, exclusions, seed):
    families = defaultdict(set)
    for index, sample in enumerate(samples):
        for alias in sample.capture_aliases:
            families[alias].add(index)
    assigned = set()
    groups = []
    for first in range(len(samples)):
        if first in assigned:
            continue
        seen, frontier = set(), [first]
        while frontier:
            index = frontier.pop()
            if index not in seen:
                seen.add(index)
                for alias in samples[index].capture_aliases:
                    frontier.extend(families[alias] - seen)
        assigned.update(seen)
        groups.append([samples[index] for index in sorted(seen)])

    rng = random.Random(seed)
    rng.shuffle(groups)
    output = []
    per_class = Counter()
    for group in groups:
        fixed = max((sample.split for sample in group), key=PRIORITY.get)
        if not fixed:
            primary = min(set().union(*(sample.classes for sample in group)), key=lambda c: (per_class[c], c))
            fixed = ("val", "test")[(per_class[primary] - 1) % 2] if per_class[primary] % 7 in (0, 1) else "train"
            per_class[primary] += 1
        keep = max(group, key=lambda item: PRIORITY[item.split])
        keep.split = fixed
        keep.group = min(item.group for item in group)
        output.append(keep)
        for sample in group:
            if sample is not keep:
                exclusions.append((sample.source, str(sample.path), "alternate frame of the same capture"))
    return output


def select_samples(samples, exclusions, seed, train_cap, evaluation_cap):
    support = Counter((name, sample.split) for sample in samples for name in sample.classes)
    candidates = sorted({name for name, _ in support})
    allowed = {name for name in candidates if support[name, "train"] >= 25
               and min(support[name, "val"], support[name, "test"]) >= 4}
    # Drop whole images with an unsupported object, then recompute class support.
    while True:
        eligible = [sample for sample in samples if sample.classes <= allowed]
        support = Counter((name, sample.split) for sample in eligible for name in sample.classes)
        reduced = {name for name in allowed if support[name, "train"] >= 25
                   and min(support[name, "val"], support[name, "test"]) >= 4}
        if reduced == allowed:
            break
        allowed = reduced

    random.Random(seed).shuffle(samples)
    selected, counts = [], Counter()
    for sample in samples:
        cap = train_cap if sample.split == "train" else evaluation_cap
        if not sample.classes <= allowed:
            reason = "class lacks reliable support in all splits"
        elif sample.split != "field" and all(counts[name, sample.split] >= cap for name in sample.classes):
            reason = "CPU-run sampling cap"
        else:
            selected.append(sample)
            counts.update((name, sample.split) for name in sample.classes)
            continue
        exclusions.append((sample.source, str(sample.path), reason))
    names = [f"tomato_{name.casefold()}" for name in CLASSES if f"tomato_{name.casefold()}" in allowed]
    return selected, names + sorted(allowed - set(names))


def write_review(out, samples):
    representatives = {}
    for sample in sorted(samples, key=lambda item: (item.split != "val", item.digest)):
        for label in sorted(sample.classes):
            key = (sample.source, label, sample.digest if sample.split == "field" else "")
            representatives.setdefault(key, sample)
    entries = sorted(representatives.items())
    for start in range(0, len(entries), 12):
        page = entries[start:start + 12]
        sheet = Image.new("RGB", (960, 240 * math.ceil(len(page) / 3)), "#151c25")
        text = ImageDraw.Draw(sheet)
        for index, ((_, label, _), sample) in enumerate(page):
            with Image.open(sample.path) as source:
                preview = source.convert("RGB")
            preview.thumbnail((312, 197), Image.Resampling.LANCZOS)
            x0, y0 = (index % 3) * 320, (index // 3) * 240
            sheet.paste(preview, (x0, y0))
            for category, x, y, w, h in sample.boxes:
                bounds = (x0 + (x - w / 2) * preview.width, y0 + (y - h / 2) * preview.height,
                          x0 + (x + w / 2) * preview.width, y0 + (y + h / 2) * preview.height)
                text.rectangle(bounds, outline="#48f4a0" if category == label else "#ffb05e", width=2)
            text.text((x0 + 3, y0 + 201), label, fill="white")
            text.text((x0 + 3, y0 + 218), f"{sample.source} · {sample.path.name[:35]}", fill="#a2b8ce")
        sheet.save(out / f"annotations_{start // 12 + 1:02d}.jpg", quality=90)


def prepare(args):
    verified = json.loads(args.extraction_report.read_text(encoding="utf-8"))
    if not verified["complete"] or Path(verified["archive"]) != args.pictures.resolve() / "archive.zip":
        raise ValueError("A completed Pictures/archive.zip verification is required.")
    archive_images = None
    if args.archive_images:
        if Path(verified["extraction_root"]) != args.pictures.resolve() / "archive":
            raise ValueError("The verification report must cover Pictures/archive.")
        folder_name = "New Plant Diseases Dataset(Augmented)"
        folder = Path(verified["extraction_root"]) / folder_name / folder_name
        archive_images = [folder / split for split in ("train", "valid")]
        if not all(path.is_dir() for path in archive_images):
            raise FileNotFoundError(f"Missing train or valid directory in {folder}")
    args.output.mkdir(parents=True, exist_ok=False)
    exclusions = []
    sources = [read_combined_plantvillage(args.combined, exclusions)] if args.combined else [
        read_plantvillage(args.pictures, args.d_village, exclusions, archive_images=archive_images)
    ]
    if args.reviewed_holdout:
        sources.append(read_reviewed_holdout(args.plantdoc_test, args.reviewed_holdout))
    inspected = []
    for source in sources:
        before = len(inspected)
        for sample in source:
            try:
                inspect_image(sample)
            except (OSError, ValueError) as exc:
                exclusions.append((sample.source, str(sample.path), str(exc)))
            else:
                inspected.append(sample)
                count = len(inspected) - before
                if count % 5000 == 0:
                    print(f"Validated {count:,} candidate images", flush=True)
        print(f"Validated {len(inspected) - before:,} candidate images", flush=True)
    print(f"Checking {len(inspected):,} images for copies across sources and splits", flush=True)
    retained = deduplicate(inspected, exclusions)
    assigned = assign_splits(retained, exclusions, args.seed)
    samples, names = select_samples(assigned, exclusions, args.seed, args.train_cap, args.eval_cap)
    class_ids = {name: index for index, name in enumerate(names)}
    if not names:
        raise ValueError("No detector classes have sufficient audited support.")
    if not all(any(name in sample.classes and sample.split == split for sample in samples)
               for name in names for split in SPLITS):
        raise ValueError("Class support is missing from at least one PlantVillage split.")
    group_splits = defaultdict(set)
    for item in samples:
        group_splits[item.group].add(item.split)
    if any(len(splits) != 1 for splits in group_splits.values()):
        raise ValueError("Capture groups cross dataset splits.")
    if len(samples) != len({item.pixels for item in samples}):
        raise ValueError("Duplicate decoded pixels remain in the dataset.")
    if len(samples) != len({item.digest for item in samples}):
        raise ValueError("Duplicate source file contents remain in the dataset.")

    # Shuffle the export order within each split after grouping and sampling.
    by_split = defaultdict(list)
    for sample in samples:
        by_split[sample.split].append(sample)
    rng = random.Random(args.seed)
    samples = []
    for split in ALL_SPLITS:
        rng.shuffle(by_split[split])
        samples.extend(by_split[split])

    for split in ALL_SPLITS:
        (args.output / "images" / split).mkdir(parents=True)
        (args.output / "labels" / split).mkdir(parents=True)
    with (args.output / "manifest.csv").open("w", encoding="utf-8", newline="") as manifest:
        writer = csv.writer(manifest)
        writer.writerow(["split", "dataset", "source_path", "leaf_mask", "dataset_image",
                         "sha256", "pixel_sha256", "capture_group", "classes", "box_count"])
        for sample in samples:
            key = sample.digest[:24]
            filename = key + sample.path.suffix.lower()
            destination = args.output / "images" / sample.split / filename
            content = sample.path.read_bytes()
            if hashlib.sha256(content).hexdigest() != sample.digest:
                raise ValueError(f"Source changed during audit: {sample.path}")
            destination.write_bytes(content)
            normalized = [
                f"{class_ids[name]} " + " ".join(f"{coord:.8f}" for coord in coords)
                for name, *coords in sample.boxes
            ]
            (args.output / "labels" / sample.split / f"{key}.txt").write_text(
                "\n".join(normalized) + "\n", encoding="utf-8"
            )
            writer.writerow([sample.split, sample.source, sample.path, sample.mask,
                             destination.relative_to(args.output).as_posix(), sample.digest, sample.pixels,
                             sample.group, "|".join(sorted(sample.classes)), len(sample.boxes)])
    write_review(args.output, samples)

    with (args.output / "exclusions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["source", "file", "reason"])
        writer.writerows(exclusions)
    counts = Counter((sample.source, sample.split) for sample in samples)
    classes = Counter((name, sample.split) for sample in samples for name in sample.classes)
    report = {
        "archive_verification": str(args.extraction_report.resolve()),
        "box_target": "One individually identifiable visible crop leaf blade or leaflet",
        "box_provenance": {"plantvillage": "Bounding rectangle of registered segmented color leaf",
                           "plantdoc_reviewed": "Manually drawn leaf boxes; source tomato class labels"},
        "source_and_split_counts": {source: {split: counts[source, split] for split in ALL_SPLITS}
                                    for source, _ in sorted(counts)},
        "class_split_counts": {name: {split: classes[name, split] for split in ALL_SPLITS} for name in names},
        "exclusions": dict(Counter(reason for _, _, reason in exclusions)),
        "seed": args.seed,
        "manifest_order": "Shuffled within each split after deduplication and group assignment, using the seed above",
        "training_image_cap_per_class": args.train_cap,
        "evaluation_image_cap_per_class": args.eval_cap,
    }
    if archive_images:
        report["archive_image_selection"] = {
            "directories": [str(path) for path in archive_images],
            "image_mask_match": "Exact archived original matched by name and bytes to the registered PlantVillage mask pair",
            "excluded_from_candidates": "Augmented or unlabeled images without a verified original-mask pair",
            "split_method": "Reassigned train/val/test after deduplicating and grouping capture families",
        }
    (args.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    dataset = {"path": args.output.resolve().as_posix(), **{split: f"images/{split}" for split in SPLITS},
               "names": dict(enumerate(names))}
    (args.output / "dataset.yaml").write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
    if any(sample.split == "field" for sample in samples):
        field_dataset = {**dataset, "test": "images/field"}
        (args.output / "field_dataset.yaml").write_text(
            yaml.safe_dump(field_dataset, sort_keys=False), encoding="utf-8"
        )
    print(json.dumps(report["source_and_split_counts"], indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pictures", type=Path, default=Path.home() / "Pictures")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--combined", type=Path, help="Reuse the image, mask and split manifest of this collection")
    source.add_argument("--archive-images", action="store_true",
                        help="Use only exact originals in Pictures/archive that have verified paired masks")
    parser.add_argument("--d-village", type=Path, default=Path("D:/archive/PlantVillage"))
    parser.add_argument("--plantdoc-test", type=Path, help="PlantDoc test directory for --reviewed-holdout")
    parser.add_argument("--reviewed-holdout", type=Path)
    parser.add_argument("--extraction-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-cap", type=int, default=100)
    parser.add_argument("--eval-cap", type=int, default=15)
    args = parser.parse_args()
    if args.reviewed_holdout and not args.plantdoc_test:
        parser.error("--reviewed-holdout requires --plantdoc-test")
    prepare(args)
