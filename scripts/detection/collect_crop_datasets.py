"""Copy six local crop datasets into coordinated train, valid and test folders."""

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import yaml


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLITS = ("train", "valid", "test")
PRIORITY = {split: i for i, split in enumerate(("", *SPLITS))}


@dataclass
class Item:
    source: str
    path: Path
    label: str
    group: str
    split: str = ""
    role: str = "images"
    member: str = ""
    sidecar: Path | None = None
    digest: str = ""


def images(folder):
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def plantvillage_id(path):
    stem = path.stem.casefold()
    if "___" in stem:
        return stem.split("___", 1)[0]
    return stem.removesuffix("_final_masked").removesuffix("_grayscale")


def collect(pictures, archives, output):
    raw = pictures / "data" / "raw"
    color = images(raw / "color")
    original_ids = {}
    for path in color:
        key = plantvillage_id(path)
        capture = path.stem.casefold().partition("___")[2] or key
        capture = re.sub(r"\s+copy(?:\s+\d+)?$", "", capture)
        capture = re.sub(r"(?<=\d)\.\d+$", "", capture)
        original_ids[key] = f"plantvillage:{path.parent.name.casefold()}:{capture}"
    for kind in ("color", "grayscale", "segmented"):
        for path in color if kind == "color" else images(raw / kind):
            key = plantvillage_id(path)
            role = "images" if kind == "color" else kind if key in original_ids else "unlinked"
            yield Item("plantvillage_data", path, path.parent.name,
                       original_ids.get(key, "plantvillage:" + key), role=role)

    augmented = pictures / "archive" / "New Plant Diseases Dataset(Augmented)" / "New Plant Diseases Dataset(Augmented)"
    for path in images(augmented):
        key = plantvillage_id(path)
        role = "augmented" if key in original_ids else "unlinked"
        yield Item("plantvillage_archive", path, path.parent.name,
                   original_ids.get(key, "plantvillage:" + key), role=role)
    for path in images(pictures / "archive" / "test"):
        yield Item("plantvillage_archive", path, "", f"archive-example:{path.name}", "test", "unlabeled")

    for dataset, pattern in (("okra", "Okra_Leaf_Dataset.zip"), ("durian", "Ten_Classes_of_Durian_Leaf_Diseases.zip")):
        archive, = pictures.rglob(pattern)
        zipped = archives.enter_context(ZipFile(archive))
        for member in sorted(zipped.namelist()):
            name = PurePosixPath(member)
            if name.parts[0] == "__MACOSX" or name.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if len(name.parts) != 4 or name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Unexpected archive member: {name}")
            _, section, label, _ = name.parts
            if dataset == "okra":
                capture = re.sub(r"-aug-\d+$", "", name.stem.casefold())
                role = "augmented" if section == "Augmented_Image_Dataset" else "images"
                split = ""
            else:
                capture = name.stem.casefold()
                role = "images"
                split = {"Train": "train", "Validation": "valid", "Test": "test"}[section]
            yield Item(dataset, archive, label, f"{dataset}:{label}:{capture}", split, role, member)

    multicrop, = (pictures / "Multi-Crop Disease Dataset").rglob("data.yaml")
    shutil.copyfile(multicrop, output / "multicrop-source.yaml")
    for split in SPLITS:
        root = multicrop.parent / split
        for path in images(root / "images"):
            key = re.sub(r"\.rf\.[a-f0-9]+$", "", path.stem, flags=re.I).casefold()
            labels = root / "labels" / (path.stem + ".txt")
            yield Item("multicrop", path, "", f"multicrop:{key}", split,
                       sidecar=labels if labels.is_file() else None,
                       role="images" if labels.is_file() else "unlabeled")

    paddy = pictures / "paddy-disease-classification"
    shutil.copyfile(paddy / "train.csv", output / "paddy-source-labels.csv")
    with (paddy / "train.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            filename, label = row["image_id"], row["label"]
            path = paddy / "train_images" / label / filename
            yield Item("paddy", path, label, f"paddy:{filename}")
    for path in images(paddy / "test_images"):
        yield Item("paddy", path, "", f"paddy:{path.name}", "test", "unlabeled")


def choose_splits(items, seed):
    parents = {}

    def find(key):
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    seen = {}
    for item in items:
        prior = seen.setdefault(item.digest, item.group)
        parents[find(item.group)] = find(prior)
    groups = defaultdict(list)
    for item in items:
        groups[find(item.group)].append(item)
    buckets = defaultdict(list)
    for key, group in groups.items():
        split = max((i.split for i in group), key=PRIORITY.get)
        primary = next((i for i in group if i.role == "images"), None)
        if split:
            for item in group:
                item.split = split
        elif primary:
            buckets[primary.source, primary.label].append(key)

    rng = random.Random(seed)
    for keys in buckets.values():
        rng.shuffle(keys)
        holdout = max(1, round(len(keys) * .15)) if len(keys) >= 3 else 0
        for index, key in enumerate(keys):
            split = "test" if index < holdout else "valid" if index < 2 * holdout else "train"
            for item in groups[key]:
                item.split = split
    return groups


def read_item(item, zips):
    return zips[item.path].read(item.member) if item.member else item.path.read_bytes()


def assemble(pictures, output, verification, seed):
    report = json.loads(verification.read_text(encoding="utf-8"))
    if not report["complete"] or Path(report["extraction_root"]) != pictures / "archive":
        raise ValueError("Pictures/archive must be verified before assembling the dataset.")
    output.mkdir(parents=True, exist_ok=False)
    for split in SPLITS:
        (output / split).mkdir()
    with ExitStack() as stack:
        items = list(collect(pictures, stack, output))
        zips = {path: stack.enter_context(ZipFile(path)) for path in {i.path for i in items if i.member}}
        for index, item in enumerate(items, 1):
            item.digest = hashlib.sha256(read_item(item, zips)).hexdigest()
            if index % 25000 == 0:
                print(f"Hashed {index:,}/{len(items):,} images", flush=True)
        groups = choose_splits(items, seed)
        counts = Counter()
        destinations = {}
        detection_counts = Counter()
        with (output / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["source", "label", "group", "split", "role", "origin", "archive_member",
                             "sha256", "output", "status", "annotation"])
            for key, items_in_group in groups.items():
                order = sorted(items_in_group, key=lambda item: (item.role != "images", item.sidecar is None))
                labels = defaultdict(set)
                for item in order:
                    if item.label and item.role == "images":
                        labels[item.digest].add(item.label)
                for item in order:
                    original_name = Path(item.member or item.path)
                    name = original_name.stem[:100] + original_name.suffix.lower()
                    split = item.split or "_extras"
                    role = item.role
                    if role == "unlinked" or len(labels[item.digest]) > 1:
                        split = "_extras"
                        role = "label_conflicts" if len(labels[item.digest]) > 1 else role
                    elif role not in ("images", "unlabeled"):
                        role = f"related/{role}"
                    destination = (Path(split) / item.source / role / item.label /
                                   (item.digest[:12] + "_" + name))
                    status = "copied"
                    annotation = ""
                    if item.digest in destinations:
                        destination = destinations[item.digest]
                        status = "exact_duplicate"
                    else:
                        target = output / destination
                        target.parent.mkdir(parents=True, exist_ok=True)
                        if item.member:
                            target.write_bytes(read_item(item, zips))
                        else:
                            shutil.copyfile(item.path, target)
                        destinations[item.digest] = destination
                    if item.sidecar:
                        label_target = (Path(split) / item.source / "labels" /
                                        (item.digest[:12] + "_" + Path(name).stem + ".txt"))
                        if status == "exact_duplicate" or role != "images":
                            suffix = hashlib.sha256(str(item.sidecar).encode()).hexdigest()[:12]
                            label_target = Path("_extras/duplicate_annotations") / f"{suffix}_{label_target.name}"
                        else:
                            detection_counts[split] += 1
                        (output / label_target).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(item.sidecar, output / label_target)
                        annotation = label_target.as_posix()
                    writer.writerow([item.source, item.label, key, split, role, item.path,
                                     item.member, item.digest, destination.as_posix(), status, annotation])
                    counts[split, item.source, role, status] += 1
                if len(destinations) and len(destinations) % 25000 == 0:
                    print(f"Copied {len(destinations):,} unique images", flush=True)
    summary = {
        "seed": seed, "unique_images": len(destinations), "source_records": sum(counts.values()),
        "counts": [{"split": s, "source": d, "role": r, "status": status, "images": n}
                   for (s, d, r, status), n in sorted(counts.items())],
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if all(detection_counts[split] for split in SPLITS):
        original_yaml = yaml.safe_load((output / "multicrop-source.yaml").read_text(encoding="utf-8"))
        detection_yaml = {
            "path": output.as_posix(),
            "train": "train/multicrop/images",
            "val": "valid/multicrop/images",
            "test": "test/multicrop/images",
            "names": original_yaml["names"],
        }
        (output / "multicrop.yaml").write_text(yaml.safe_dump(detection_yaml, sort_keys=False), encoding="utf-8")
    (output / "README.md").write_text(
        """# Bộ dữ liệu cây trồng đã chia tập

Mỗi tập train, valid và test chứa thư mục riêng theo nguồn. Thư mục images chứa ảnh chính.
Với dữ liệu phân loại, thư mục con trong images là nhãn gốc. Với Multi-Crop, labels
chứa nhãn hộp YOLO đi kèm. multicrop-source.yaml lưu bảng mã lớp gốc.

PlantVillage bản gốc, đậu bắp và dữ liệu lúa có nhãn được chia theo lớp và nhóm ảnh
với tỷ lệ mục tiêu 70/15/15. Sầu riêng và Multi-Crop ưu tiên giữ tập chia sẵn.
Các nhóm trùng được giữ trong cùng tập, ưu tiên test rồi valid khi có xung đột.

Ảnh tăng cường, ảnh xám và ảnh tách nền có liên kết nằm trong related của cùng tập
với ảnh gốc. Dùng images để đánh giá. Thư mục unlabeled giữ ảnh chưa có nhãn xác nhận.
_extras giữ ảnh không truy được ảnh gốc hoặc có xung đột để kiểm tra riêng.
manifest.csv ghi cả bản ghi trùng và đường dẫn đến bản ảnh được giữ.

Bộ này giữ nhãn của từng nguồn. Các nguồn phân loại và phát hiện vẫn dùng định dạng
gốc. Kiểm tra trùng dựa vào SHA-256 và mã nhóm nhận diện được từ tên ảnh. Ảnh gần
giống nhưng khác nội dung tệp và tên có thể còn sót. Không dùng các tập này làm
chuẩn đánh giá độc lập cho bộ phát hiện lá nếu chưa kiểm tra lại nhãn hộp.
""",
        encoding="utf-8",
    )
    print(f"Finished: {len(destinations):,} unique images from {sum(counts.values()):,} records", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pictures", type=Path, default=Path.home() / "Pictures")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    assemble(args.pictures.resolve(), args.output.resolve(), args.verification, args.seed)
